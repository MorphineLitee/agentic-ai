"""Turn a raw rule / process JSON into a canonical document.

One rule == one retrieval unit (structure-aware chunking): a rule is small and
self-contained, so splitting it would only separate a key from its amount check.

For every document we build:
  * ``logic``       - the semantic fields only (no ids, names, provenance), cleaned and
                      order-normalised. Used for the exact-duplicate hash, the structural
                      similarity score and the field-level diff.
  * ``text``        - readable text used for the embedding and for BM25.
  * ``logic_hash``  - sha256 of ``logic``; two rules with the same hash do the same thing
                      even if their id / name / description differ.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

RULE_LOGIC_FIELDS = (
    "pattern", "one_side", "keys", "lookups", "filters", "amount_check", "params",
    "on_multiple_candidates", "partial_match", "require_both_sides", "custom_sql",
    "closest_pattern", "reason",
)
PROCESS_LOGIC_FIELDS = (
    "source_table", "id_column", "date_column", "side_from", "side_column", "credit_value",
    "debit_value", "amount_column", "amount_is_signed", "debit_sign", "abs_column",
    "global_filters",
)
# lists whose order carries no meaning -> sorted before hashing / diffing
UNORDERED_LISTS = ("keys", "lookups", "filters", "global_filters")


# ----------------------------------------------------------------------------- cleaning
def unwrap(obj: Any) -> Any:
    """Strip provenance wrappers: {"value": x, "source": "..."} -> x (recursively)."""
    if isinstance(obj, dict):
        if "value" in obj and "source" in obj:
            return unwrap(obj["value"])
        return {k: unwrap(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unwrap(v) for v in obj]
    return obj


def _clean(obj: Any) -> Any:
    """Drop None / empty containers, make 1.0 == 1, collapse whitespace in strings."""
    if isinstance(obj, dict):
        out = {k: _clean(v) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v is not None and v != [] and v != {}}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, str):
        return " ".join(obj.split())
    return obj


def _dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def build_logic(raw: dict, doc_type: str) -> dict:
    fields = RULE_LOGIC_FIELDS if doc_type == "rule" else PROCESS_LOGIC_FIELDS
    logic = _clean({f: raw[f] for f in fields if f in raw})
    for f in UNORDERED_LISTS:
        if isinstance(logic.get(f), list):
            logic[f] = sorted(logic[f], key=_dump)
    return logic


def hash_logic(logic: dict) -> str:
    return "sha256:" + hashlib.sha256(_dump(logic).encode()).hexdigest()


# ----------------------------------------------------------------------------- text
def _key_text(k: dict) -> str:
    s = (f"Match key '{k.get('role', '?')}': credit column {k.get('credit_column')} "
         f"vs debit column {k.get('debit_column')}, compare {k.get('compare')}")
    if k.get("extract_pattern"):
        s += f", extract regex {k['extract_pattern']} from {k.get('extract_from', 'side')}"
    if k.get("fuzzy_method"):
        s += f", fuzzy {k['fuzzy_method']} threshold {k.get('fuzzy_threshold')}"
    if k.get("normalize"):
        s += ", normalize " + ", ".join(k["normalize"])
    return s


def _rule_text(raw: dict, logic: dict) -> str:
    L = []
    if raw.get("name"):
        L.append(f"Rule name: {raw['name']}")
    if raw.get("description"):
        L.append(f"Description: {raw['description']}")
    pat = f"Pattern: {logic.get('pattern')}"
    if logic.get("one_side"):
        pat += f" (the single row is on the {logic['one_side']} side)"
    L.append(pat)
    keys = logic.get("keys", [])
    L.extend(_key_text(k) for k in keys) if keys else L.append(
        "Match keys: none (matching on amount and date only)")
    for lk in logic.get("lookups", []):
        L.append(
            f"Lookup: on {lk.get('side')} side convert {lk.get('from_column')} using table "
            f"{lk.get('lookup_table')} (key {lk.get('lookup_key')}) returning "
            f"{lk.get('return_column')} as {lk.get('as')}; if not found {lk.get('if_not_found')}")
    for f in logic.get("filters", []):
        L.append(f"Filter: {f.get('column')} {f.get('op')} {f.get('value', '')}".strip())
    if logic.get("amount_check"):
        L.append(f"Amount check: {logic['amount_check']}")
    params = logic.get("params", {})
    if params:
        L.append("Parameters: " + ", ".join(f"{k}={v}" for k, v in sorted(params.items())))
    for f in ("on_multiple_candidates", "partial_match", "require_both_sides"):
        if f in logic:
            L.append(f"{f.replace('_', ' ').capitalize()}: {logic[f]}")
    if logic.get("custom_sql"):
        L.append(f"Custom SQL: {logic['custom_sql']}")
    if logic.get("reason"):
        L.append(f"Unsupported because: {logic['reason']}")
    if logic.get("closest_pattern"):
        L.append(f"Closest supported pattern: {logic['closest_pattern']}")
    if raw.get("source_text"):
        L.append(f"Original text: {raw['source_text']}")
    if raw.get("investigation_hints"):
        L.append("Investigation hints: " + ", ".join(raw["investigation_hints"]))
    return "\n".join(L)


def _process_text(raw: dict, logic: dict) -> str:
    L = [f"Process: {raw.get('name', raw.get('process_id'))}"]
    for k, v in logic.items():
        L.append(f"{k.replace('_', ' ')}: {_dump(v) if isinstance(v, (list, dict)) else v}")
    if raw.get("rule_order"):
        L.append("Rule order: " + ", ".join(raw["rule_order"]))
    return "\n".join(L)


# ----------------------------------------------------------------------------- document
@dataclass
class RuleDoc:
    doc_type: str                 # "rule" | "process"
    doc_id: Optional[str]         # None for an incoming rule that has no id
    raw: dict                     # unwrapped full JSON (incl. provenance fields)
    logic: dict
    text: str
    logic_hash: str
    process_id: Optional[str] = None
    name: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def store_id(self) -> str:
        return f"{self.doc_type}:{self.doc_id}"


def classify(item: Any) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    if "process_id" in item and "source_table" in item:
        return "process"
    if "pattern" in item or "rule_id" in item or "rule_no" in item:
        return "rule"
    return None


def build_doc(item: dict, process_of_rule: Optional[dict[str, str]] = None) -> RuleDoc:
    doc_type = classify(item)
    if doc_type is None:
        raise ValueError("Not a rule or process-settings object (need 'pattern'/'rule_id' "
                         "or 'process_id'+'source_table').")
    raw = unwrap(item)
    logic = build_logic(raw, doc_type)
    if doc_type == "process":
        doc_id, process_id = raw["process_id"], raw["process_id"]
        text = _process_text(raw, logic)
    else:
        doc_id = raw.get("rule_id") or (
            f"unsupported-{raw['rule_no']}" if "rule_no" in raw else None)
        process_id = raw.get("process_id") or (process_of_rule or {}).get(raw.get("rule_id"))
        text = _rule_text(raw, logic)
    return RuleDoc(doc_type=doc_type, doc_id=doc_id, raw=raw, logic=logic, text=text,
                   logic_hash=hash_logic(logic), process_id=process_id,
                   name=raw.get("name") or "")


def extract_documents(payload: Any) -> list[RuleDoc]:
    """Accept one rule, a list of rules, or a whole sample-style document with sections."""
    items: list[dict] = []

    def walk(node: Any, depth: int = 0) -> None:
        if classify(node):
            items.append(node)
        elif isinstance(node, list):
            for n in node:
                walk(n, depth + 1)
        elif isinstance(node, dict) and depth < 2:
            for v in node.values():
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)

    walk(payload)
    process_of_rule: dict[str, str] = {}
    for it in items:
        if classify(it) == "process":
            for rid in it.get("rule_order", []):
                process_of_rule[rid] = it["process_id"]

    merged: dict[str, RuleDoc] = {}
    out: list[RuleDoc] = []
    for it in items:
        doc = build_doc(it, process_of_rule)
        if doc.doc_id is None:
            out.append(doc)
            continue
        if doc.store_id in merged:
            # same id seen twice (e.g. a rule and its stored-with-provenance form):
            # later fields win, fields only the earlier copy has are kept.
            prev = merged[doc.store_id]
            combined = {**prev.raw, **doc.raw}
            doc = build_doc(combined, process_of_rule)
            out[out.index(prev)] = doc
        else:
            out.append(doc)
        merged[doc.store_id] = doc
    return out
