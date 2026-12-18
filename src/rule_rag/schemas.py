from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel


class Verdict(str, Enum):
    exact_duplicate = "exact_duplicate"      # identical logic, only id/name/description differ
    near_duplicate = "near_duplicate"        # same intent, tiny differences (e.g. tolerance)
    similar_variant = "similar_variant"      # same pattern/idea, meaningfully different
    related = "related"                      # shares some traits only


class Action(str, Enum):
    reuse_existing = "reuse_existing"
    modify_existing = "modify_existing"
    create_new_rule = "create_new_rule"


# ---- the LLM fills these (OpenAI structured output: every field required) ----
class Option(BaseModel):
    rule_id: str
    verdict: Verdict
    why_similar: str
    key_differences: list[str]
    suggested_action: Action
    rationale: str


class Analysis(BaseModel):
    summary: str
    options: list[Option]
    recommendation: str


# ---- API response ----
class CandidateInfo(BaseModel):
    rule_id: Optional[str]
    doc_type: str
    name: str
    process_id: Optional[str]
    final_score: float
    retrieval_score: float
    structural_score: float
    dense_similarity: Optional[float]
    exact_logic_match: bool
    differences: list[dict[str, Any]]
    rule: dict[str, Any]


class CheckResponse(BaseModel):
    status: Literal["exact_duplicate", "similar_found", "no_similar_found"]
    incoming_logic_hash: str
    candidates: list[CandidateInfo]
    analysis: Optional[Analysis]
