from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from fastapi import Body, Depends, FastAPI, HTTPException, Query
from openai import OpenAIError

from .config import get_settings
from .embeddings import OpenAIEmbedder
from .llm import LLMError, OpenAILLM
from .pipeline import RulePipeline
from .schemas import CheckResponse
from .store import RuleStore

app = FastAPI(title="Reconciliation Rule RAG", version="1.0.0")


@lru_cache
def get_pipeline() -> RulePipeline:
    s = get_settings()
    embedder = OpenAIEmbedder(s.openai_api_key, s.embedding_model)
    store = RuleStore(s.chroma_path, s.collection_name, s.embedding_model)
    return RulePipeline(store, embedder, OpenAILLM(s.openai_api_key, s.chat_model), s)


def _guard(fn):
    try:
        return fn()
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (LLMError, OpenAIError) as e:
        raise HTTPException(502, f"OpenAI error: {e}")


@app.get("/health")
def health(p: RulePipeline = Depends(get_pipeline)) -> dict:
    return {"status": "ok", "stored_documents": p.store.count()}


@app.post("/rules/check", response_model=CheckResponse)
def check_rule(rule: Any = Body(..., description="One rule JSON"),
               top_k: Optional[int] = Query(None, ge=1, le=20),
               p: RulePipeline = Depends(get_pipeline)):
    """Send a rule JSON; get back similar stored rules and the LLM's options."""
    return _guard(lambda: p.check(rule, top_k))


@app.post("/rules/ingest")
def ingest(payload: Any = Body(..., description="A rule, a list of rules, or a full sample-style document"),
           reset: bool = Query(False, description="Delete everything first"),
           p: RulePipeline = Depends(get_pipeline)):
    """Add / update rules in the library (upsert by rule_id)."""
    return _guard(lambda: p.ingest(payload, reset))


@app.get("/rules/{rule_id}")
def get_rule(rule_id: str, p: RulePipeline = Depends(get_pipeline)):
    import json
    doc = p.store.get(f"rule:{rule_id}")
    if not doc:
        raise HTTPException(404, f"Rule '{rule_id}' not found")
    return json.loads(doc["raw_json"])
