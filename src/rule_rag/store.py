from __future__ import annotations

import json
from typing import Optional

import chromadb

from .canonical import RuleDoc


class RuleStore:
    """Thin ChromaDB wrapper. Embeddings are supplied by us, never by Chroma."""

    def __init__(self, path: str, collection_name: str, embedding_model: str,
                 client: Optional[chromadb.ClientAPI] = None):
        self.client = client or chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
        )
        stored = (self.col.metadata or {}).get("embedding_model")
        if stored and stored != embedding_model:
            raise RuntimeError(
                f"Collection '{collection_name}' was built with embedding model '{stored}', "
                f"but '{embedding_model}' is configured. Re-ingest with --reset.")

    def count(self) -> int:
        return self.col.count()

    def reset(self) -> None:
        ids = self.col.get(include=[])["ids"]
        if ids:
            self.col.delete(ids=ids)

    def upsert(self, docs: list[RuleDoc], embeddings: list[list[float]]) -> None:
        if not docs:
            return
        self.col.upsert(
            ids=[d.store_id for d in docs],
            embeddings=embeddings,
            documents=[d.text for d in docs],
            metadatas=[{
                "doc_type": d.doc_type,
                "doc_id": d.doc_id,
                "name": d.name,
                "process_id": d.process_id or "",
                "pattern": d.logic.get("pattern", ""),
                "logic_hash": d.logic_hash,
                "logic_json": json.dumps(d.logic, ensure_ascii=False),
                "raw_json": json.dumps(d.raw, ensure_ascii=False),
            } for d in docs],
        )

    def query_dense(self, embedding: list[float], doc_type: str, n: int) -> list[tuple[str, float]]:
        total = len(self.col.get(where={"doc_type": doc_type}, include=[])["ids"])
        if total == 0:
            return []
        res = self.col.query(query_embeddings=[embedding], n_results=min(n, total),
                             where={"doc_type": doc_type}, include=["distances"])
        # cosine distance -> similarity
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def all_docs(self, doc_type: str) -> list[dict]:
        res = self.col.get(where={"doc_type": doc_type}, include=["documents", "metadatas"])
        return [{"store_id": i, "text": t, **m}
                for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def get(self, store_id: str) -> Optional[dict]:
        res = self.col.get(ids=[store_id], include=["documents", "metadatas"])
        if not res["ids"]:
            return None
        return {"store_id": res["ids"][0], "text": res["documents"][0], **res["metadatas"][0]}
