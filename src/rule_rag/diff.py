"""Deterministic comparison of two rule `logic` dicts.

The LLM is *given* these differences instead of being asked to find them, so it cannot
invent or miss a field-level difference.
"""
from __future__ import annotations

import json
from typing import Any


def _j(x: Any) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def diff_logic(incoming: dict, existing: dict) -> list[dict]:
    out: list[dict] = []
    for f in sorted(set(incoming) | set(existing)):
        a, b = incoming.get(f), existing.get(f)
        if a == b:
            continue
        if f == "params" and isinstance(a, dict) and isinstance(b, dict):
            for p in sorted(set(a) | set(b)):
                if a.get(p) != b.get(p):
                    out.append({"field": f"params.{p}", "incoming": a.get(p), "existing": b.get(p)})
        elif isinstance(a, list) or isinstance(b, list):
            sa, sb = {_j(x): x for x in a or []}, {_j(x): x for x in b or []}
            out.append({"field": f,
                        "only_in_incoming": [sa[k] for k in sa if k not in sb],
                        "only_in_existing": [sb[k] for k in sb if k not in sa]})
        else:
            out.append({"field": f, "incoming": a, "existing": b})
    return out


# ------------------------------------------------------------------- structural similarity
def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _key_sig(k: dict) -> tuple:
    return (k.get("credit_column"), k.get("debit_column"), k.get("compare"))


def structural_similarity(a: dict, b: dict, doc_type: str = "rule") -> float:
    """0..1 field-level similarity. Weights: pattern .25, amount_check .15, match keys .30,
    params .15, lookups+filters .10, one_side/on_multiple .05."""
    if doc_type != "rule":
        return _jaccard({f"{k}={_j(v)}" for k, v in a.items()},
                        {f"{k}={_j(v)}" for k, v in b.items()})
    s = 0.25 * (a.get("pattern") == b.get("pattern"))
    s += 0.15 * (a.get("amount_check") == b.get("amount_check"))
    s += 0.30 * _jaccard({_key_sig(k) for k in a.get("keys", [])},
                         {_key_sig(k) for k in b.get("keys", [])})
    pa, pb = a.get("params", {}), b.get("params", {})
    names = set(pa) | set(pb)
    s += 0.15 * (1.0 if not names else sum(pa.get(n) == pb.get(n) for n in names) / len(names))
    s += 0.10 * _jaccard({_j(x) for x in a.get("lookups", []) + a.get("filters", [])},
                         {_j(x) for x in b.get("lookups", []) + b.get("filters", [])})
    s += 0.05 * ((a.get("one_side") == b.get("one_side")) +
                 (a.get("on_multiple_candidates") == b.get("on_multiple_candidates"))) / 2
    return float(s)
