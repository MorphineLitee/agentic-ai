# Reconciliation Rule RAG

Send a rule JSON -> find similar rules already in the library -> LLM lays out the options
(reuse / modify / create new).

## Setup
    .venv/bin/pip install -r requirements.txt
    # put a real key in .env:  OPENAI_API_KEY=sk-...
    PYTHONPATH=src .venv/bin/python -m rule_rag.ingest data/sample_rules.json --reset
    .venv/bin/uvicorn rule_rag.api:app --app-dir src --reload

## Use
    curl -X POST localhost:8000/rules/check -H 'content-type: application/json' -d @my_rule.json
    # POST /rules/ingest  (rule, list, or full sample-style document; upsert by rule_id)
    # GET  /rules/{rule_id}   GET /health        Docs: http://localhost:8000/docs

## Pipeline
1. One rule = one chunk; provenance wrappers `{"value","source"}` are unwrapped.
2. Logic hash (ignores id/name/description/priority/provenance) -> exact duplicates.
3. Hybrid retrieval: OpenAI embeddings in Chroma (cosine) + BM25, fused with RRF.
4. Re-rank: 0.35 * fused + 0.65 * field-level structural similarity; drop below MIN_SCORE.
5. Deterministic field diff per candidate, then the LLM (structured output) explains options.
   Hallucinated rule ids are dropped; exact duplicates are pinned by the machine check.

## Tests (offline, fake embeddings + fake LLM)
    .venv/bin/python -m pytest
