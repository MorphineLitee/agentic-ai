from __future__ import annotations

from typing import Any, Optional

from .canonical import RuleDoc, extract_documents
from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .retrieval import HybridRetriever
from .schemas import CandidateInfo, CheckResponse
from .store import RuleStore


class RulePipeline:
    def __init__(self, store: RuleStore, embedder: Embedder, llm: LLM, settings: Settings):
        self.store, self.embedder, self.llm, self.s = store, embedder, llm, settings
        self.retriever = HybridRetriever(store, embedder, settings)

    # ------------------------------------------------------------------ ingest
    def ingest(self, payload: Any, reset: bool = False) -> dict:
        docs = extract_documents(payload)
        if not docs:
            raise ValueError("No rules or process settings found in the payload.")
        missing = [d for d in docs if d.doc_id is None]
        if missing:
            raise ValueError(f"{len(missing)} item(s) have no rule_id / rule_no / process_id; "
                             "cannot store them.")
        if reset:
            self.store.reset()
        self.store.upsert(docs, self.embedder.embed([d.text for d in docs]))
        return {"ingested": len(docs),
                "rules": sum(d.doc_type == "rule" for d in docs),
                "processes": sum(d.doc_type == "process" for d in docs),
                "total_in_store": self.store.count()}

    # ------------------------------------------------------------------ check
    def check(self, payload: Any, top_k: Optional[int] = None) -> CheckResponse:
        docs = extract_documents(payload)
        if len(docs) != 1:
            raise ValueError(f"Send exactly one rule per check; found {len(docs)} objects.")
        query: RuleDoc = docs[0]

        cands = self.retriever.retrieve(query, top_k)
        info = [CandidateInfo(
            rule_id=c.rule_id, doc_type=c.doc_type, name=c.name, process_id=c.process_id,
            final_score=round(c.final_score, 4), retrieval_score=round(c.retrieval_score, 4),
            structural_score=round(c.structural_score, 4),
            dense_similarity=None if c.dense_similarity is None else round(c.dense_similarity, 4),
            exact_logic_match=c.exact_logic_match, differences=c.differences, rule=c.raw,
        ) for c in cands]

        if not cands:
            return CheckResponse(status="no_similar_found", incoming_logic_hash=query.logic_hash,
                                 candidates=[], analysis=None)
        analysis = self.llm.compare(query, cands)
        status = "exact_duplicate" if any(c.exact_logic_match for c in cands) else "similar_found"
        return CheckResponse(status=status, incoming_logic_hash=query.logic_hash,
                             candidates=info, analysis=analysis)
