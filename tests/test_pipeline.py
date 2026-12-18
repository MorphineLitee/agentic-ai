import copy
import hashlib
import json
import math
import re
from pathlib import Path

import chromadb
import pytest
from fastapi.testclient import TestClient

from rule_rag import api
from rule_rag.canonical import extract_documents
from rule_rag.config import Settings
from rule_rag.pipeline import RulePipeline
from rule_rag.retrieval import Candidate
from rule_rag.schemas import Action, Analysis, Option, Verdict
from rule_rag.store import RuleStore

SAMPLE = json.loads((Path(__file__).parents[1] / "data" / "sample_rules.json").read_text())


class FakeEmbedder:
    """Deterministic hashed bag-of-words; similar text -> similar vector. No network."""
    model = "fake-embed"

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 256
            for tok in re.findall(r"[a-z0-9_]+", t.lower()):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def compare(self, incoming, candidates: list[Candidate]) -> Analysis:
        self.calls += 1
        return Analysis(
            summary=f"{len(candidates)} candidates",
            options=[Option(rule_id=c.rule_id,
                            verdict=Verdict.exact_duplicate if c.exact_logic_match else Verdict.similar_variant,
                            why_similar="x", key_differences=[d["field"] for d in c.differences],
                            suggested_action=Action.reuse_existing if c.exact_logic_match else Action.modify_existing,
                            rationale="y") for c in candidates],
            recommendation="r")


@pytest.fixture
def pipe(tmp_path):
    s = Settings(openai_api_key="", chroma_path=str(tmp_path))
    store = RuleStore(str(tmp_path), "test_rules", "fake-embed", client=chromadb.PersistentClient(path=str(tmp_path)))
    p = RulePipeline(store, FakeEmbedder(), FakeLLM(), s)
    p.ingest(SAMPLE)
    return p


def rule(rid):
    return next(r for r in SAMPLE["2_rules"] if r["rule_id"] == rid)


# ---------------------------------------------------------------- parsing
def test_sample_document_is_split_into_docs():
    docs = extract_documents(SAMPLE)
    kinds = [d.doc_type for d in docs]
    assert kinds.count("process") == 2
    ids = {d.doc_id for d in docs if d.doc_type == "rule"}
    assert {"VP-R1", "VP-R2", "SC-RA", "FX-R1", "unsupported-3"} <= ids
    assert len([d for d in docs if d.doc_id == "VP-R2"]) == 1  # section 2 + 4 merged


def test_provenance_wrappers_are_unwrapped_and_hash_equal():
    plain = extract_documents(rule("VP-R2"))[0]
    stored = extract_documents(SAMPLE["4_stored_rule_with_provenance"])[0]
    assert stored.logic == plain.logic
    assert stored.logic_hash == plain.logic_hash


def test_process_id_attached_from_rule_order():
    docs = {d.doc_id: d for d in extract_documents(SAMPLE)}
    assert docs["VP-R1"].process_id == "vendor_payments"
    assert docs["SC-RA"].process_id == "suspense_clearing"
    assert docs["AP-R4"].process_id is None


def test_hash_ignores_id_name_description_and_null_params():
    r = copy.deepcopy(rule("VP-R1"))
    r.update(rule_id="NEW", name="other", description="other", priority=7)
    r["params"] = {"tolerance": 0.0}  # 0.0 == 0, missing date_window == null
    assert extract_documents(r)[0].logic_hash == extract_documents(rule("VP-R1"))[0].logic_hash


# ---------------------------------------------------------------- retrieval
def test_exact_duplicate_detected_even_with_new_id(pipe):
    r = copy.deepcopy(rule("VP-R1"))
    r.update(rule_id="MY-NEW", name="Same thing, new name", description="totally reworded")
    res = pipe.check(r)
    assert res.status == "exact_duplicate"
    assert res.candidates[0].rule_id == "VP-R1" and res.candidates[0].exact_logic_match
    assert res.analysis.options[0].verdict == Verdict.exact_duplicate


def test_variant_finds_original_first_and_reports_difference(pipe):
    r = copy.deepcopy(rule("VP-R2"))
    r["rule_id"] = "VP-R2-B"
    r["params"]["tolerance"] = 2.0
    res = pipe.check(r)
    assert res.status == "similar_found"
    top = res.candidates[0]
    assert top.rule_id == "VP-R2" and not top.exact_logic_match
    assert any(d["field"] == "params.tolerance" and d["incoming"] == 2 and d["existing"] == 1
               for d in top.differences)


def test_vendor_lookup_rule_retrieves_vnd_r1(pipe):
    r = copy.deepcopy(rule("VND-R1"))
    r["rule_id"] = "X"
    r["lookups"][0]["if_not_found"] = "keep_row"
    assert pipe.check(r).candidates[0].rule_id == "VND-R1"


def test_unrelated_rule_returns_no_similar_and_skips_llm(pipe):
    pipe.s.min_score = 0.99
    weird = {"rule_id": "Z", "pattern": "graph_cluster", "amount_check": "median_within",
             "keys": [{"role": "geo", "credit_column": "lat", "debit_column": "lon", "compare": "haversine"}]}
    llm = pipe.llm
    res = pipe.check(weird)
    assert res.status == "no_similar_found" and res.analysis is None and llm.calls == 0


def test_check_rejects_multiple_objects(pipe):
    with pytest.raises(ValueError):
        pipe.check(SAMPLE)


def test_ingest_is_idempotent(pipe):
    before = pipe.store.count()
    pipe.ingest(SAMPLE)
    assert pipe.store.count() == before


def test_hallucinated_rule_ids_are_dropped():
    from rule_rag.llm import _sanitize
    c = Candidate("rule:A", "A", "rule", "", None, {}, {}, exact_logic_match=False)
    a = Analysis(summary="", recommendation="", options=[
        Option(rule_id="A", verdict=Verdict.exact_duplicate, why_similar="", key_differences=[],
               suggested_action=Action.reuse_existing, rationale=""),
        Option(rule_id="GHOST", verdict=Verdict.related, why_similar="", key_differences=[],
               suggested_action=Action.create_new_rule, rationale="")])
    out = _sanitize(a, [c])
    assert [o.rule_id for o in out.options] == ["A"]
    assert out.options[0].verdict == Verdict.near_duplicate  # not exact per the machine check


# ---------------------------------------------------------------- API
def test_api_end_to_end(pipe):
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    c = TestClient(api.app)
    assert c.get("/health").json()["stored_documents"] > 0
    r = c.post("/rules/check", json=rule("VP-R3"), params={"top_k": 3})
    assert r.status_code == 200 and r.json()["candidates"][0]["rule_id"] == "VP-R3"
    assert c.post("/rules/check", json=SAMPLE).status_code == 422
    assert c.get("/rules/VP-R2").json()["rule_id"] == "VP-R2"
    assert c.get("/rules/NOPE").status_code == 404
    api.app.dependency_overrides.clear()
