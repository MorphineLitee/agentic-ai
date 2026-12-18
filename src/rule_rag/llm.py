from __future__ import annotations

import json
from typing import Protocol

from .canonical import RuleDoc
from .retrieval import Candidate
from .schemas import Analysis, Verdict


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def compare(self, incoming: RuleDoc, candidates: list[Candidate]) -> Analysis: ...


SYSTEM = """You help operations staff avoid creating duplicate reconciliation rules.
You receive an INCOMING rule and CANDIDATE rules already stored in the rule library.
For each candidate you also get scores and a machine-computed list of field differences.

Rules:
- Use only the data provided. Never invent rules, fields or differences.
- Describe differences using the provided `differences` list; translate them into plain
  business language (e.g. "tolerance is 1 rupee vs 0").
- Return one option per candidate, best first, using the candidate's exact rule_id.
- verdict: exact_duplicate (only if exact_logic_match is true), near_duplicate (same intent,
  minor parameter differences), similar_variant (same idea but a meaningful difference in
  keys, pattern, amount check or filters), related (shares only some traits).
- suggested_action: reuse_existing, modify_existing, or create_new_rule.
- Be concise: why_similar and rationale are one or two sentences each.
- `recommendation` is the single best next step for the user."""


class OpenAILLM:
    def __init__(self, api_key: str, model: str):
        if not api_key or len(api_key) < 10:
            raise RuntimeError("OPENAI_API_KEY is missing or looks like a placeholder. "
                               "Set a real key in .env.")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def compare(self, incoming: RuleDoc, candidates: list[Candidate]) -> Analysis:
        payload = {
            "incoming": {"name": incoming.name, "logic": incoming.logic,
                         "description": incoming.raw.get("description")},
            "candidates": [{
                "rule_id": c.rule_id, "name": c.name, "process_id": c.process_id,
                "description": c.raw.get("description"), "logic": c.logic,
                "exact_logic_match": c.exact_logic_match,
                "final_score": round(c.final_score, 3),
                "differences": c.differences,
            } for c in candidates],
        }
        resp = self.client.chat.completions.parse(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            response_format=Analysis,
        )
        msg = resp.choices[0].message
        if msg.parsed is None:
            raise LLMError(f"Model returned no structured answer (refusal: {msg.refusal})")
        return _sanitize(msg.parsed, candidates)


def _sanitize(analysis: Analysis, candidates: list[Candidate]) -> Analysis:
    """Guard against hallucination: drop options for unknown ids, pin exact duplicates."""
    exact = {c.rule_id for c in candidates if c.exact_logic_match}
    known = {c.rule_id for c in candidates}
    opts = [o for o in analysis.options if o.rule_id in known]
    for o in opts:
        if o.rule_id in exact:
            o.verdict = Verdict.exact_duplicate
        elif o.verdict == Verdict.exact_duplicate:
            o.verdict = Verdict.near_duplicate
    analysis.options = opts
    return analysis
