"""Hybrid retrieval + structural re-ranking.

1. dense   : cosine search in Chroma (semantic: "same idea, different words")
2. sparse  : BM25 over the same texts (lexical: column names, regexes, ids)
3. fusion  : reciprocal rank fusion of the two ranked lists
4. rerank  : final = w_retrieval * fused + w_structure * structural field similarity
5. exact   : rules with an identical logic hash are always included and flagged
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from rank_bm25 import BM25Okapi

from .canonical import RuleDoc
from .config import Settings
from .diff import diff_logic, structural_similarity
from .embeddings import Embedder
from .store import RuleStore




def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for t in re.findall(r"[a-z0-9_]+", text.lower()):
        toks.append(t)
        if "_" in t:
            toks.extend(p for p in t.split("_") if p)
    return toks


@dataclass
class Candidate:
    store_id: str
    rule_id: Optional[str]
    doc_type: str
    name: str
    process_id: Optional[str]
    raw: dict
    logic: dict
    dense_similarity: Optional[float] = None
    retrieval_score: float = 0.0
    structural_score: float = 0.0
    final_score: float = 0.0
    exact_logic_match: bool = False
    differences: list[dict] = field(default_factory=list)


class HybridRetriever:
    def __init__(self, store: RuleStore, embedder: Embedder, settings: Settings):
        self.store, self.embedder, self.s = store, embedder, settings

    def retrieve(self, query: RuleDoc, top_k: Optional[int] = None) -> list[Candidate]:
        s = self.s
        top_k = top_k or s.top_k
        docs = self.store.all_docs(query.doc_type)
        if not docs:
            return []
        by_id = {d["store_id"]: d for d in docs}

        # 1. dense
        q_emb = self.embedder.embed([query.text])[0]
        dense = self.store.query_dense(q_emb, query.doc_type, s.dense_k)
        dense_sim = dict(dense)

        # 2. sparse (corpus is rebuilt per query: cheap for thousands of rules and always fresh)
        bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])
        scores = bm25.get_scores(tokenize(query.text))
        sparse = sorted(((d["store_id"], sc) for d, sc in zip(docs, scores) if sc > 0),
                        key=lambda x: -x[1])[:s.sparse_k]

        # 3. reciprocal rank fusion, normalised so "rank 1 in both lists" == 1.0
        fused: dict[str, float] = {}
        for ranked in (dense, sparse):
            for rank, (sid, _) in enumerate(ranked):
                fused[sid] = fused.get(sid, 0.0) + 1.0 / (s.rrf_k + rank + 1)
        max_rrf = 2.0 / (s.rrf_k + 1)

        # exact logic matches are always candidates
        exact_ids = {d["store_id"] for d in docs if d["logic_hash"] == query.logic_hash}
        for sid in exact_ids:
            fused.setdefault(sid, 0.0)

        # 4. rerank
        cands: list[Candidate] = []
        for sid, f in fused.items():
            d = by_id[sid]
            logic = json.loads(d["logic_json"])
            c = Candidate(
                store_id=sid, rule_id=d["doc_id"], doc_type=d["doc_type"], name=d["name"],
                process_id=d["process_id"] or None, raw=json.loads(d["raw_json"]), logic=logic,
                dense_similarity=dense_sim.get(sid),
                retrieval_score=min(f / max_rrf, 1.0),
                structural_score=structural_similarity(query.logic, logic, query.doc_type),
                exact_logic_match=sid in exact_ids,
            )
            c.final_score = 1.0 if c.exact_logic_match else (
                s.w_retrieval * c.retrieval_score + s.w_structure * c.structural_score)
            if c.final_score >= s.min_score:
                c.differences = diff_logic(query.logic, logic)
                cands.append(c)
        cands.sort(key=lambda c: -c.final_score)
        return cands[:top_k]
