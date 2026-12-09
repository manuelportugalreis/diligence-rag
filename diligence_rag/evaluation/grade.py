"""Grading: deterministic where possible (numbers, abstention, retrieval), LLM judge only for prose."""
from __future__ import annotations

from dataclasses import dataclass

from .. import numbers
from ..chunk import Chunk
from ..generate import Draft
from ..llm import LLM, LLMError, LLMResult, parse_json
from ..retrieve import Hit
from ..verify import norm, verify
from .golden import GoldItem, chunk_has_value

SYSTEM_JUDGE = """You grade a due-diligence assistant. Compare the CANDIDATE answer with the REFERENCE answer
and the EVIDENCE from the filing. The candidate is correct if it states the key facts of the reference
(paraphrase is fine, extra accurate detail is fine) and contradicts nothing in the evidence.
Reply with JSON only: {"correct": true or false, "reason": "one short sentence"}"""


@dataclass(frozen=True)
class Grade:
    correct_if_answered: bool  # would the candidate text be right if shown?
    method: str  # numeric | abstain | judge
    note: str = ""
    calls: tuple[LLMResult, ...] = ()


def is_gold_chunk(item: GoldItem, chunk: Chunk) -> bool:
    if item.ticker and (chunk.ticker != item.ticker or chunk.fiscal_year != item.year):
        return False
    if item.qtype == "numeric" and item.truth_value is not None:
        return chunk_has_value(chunk, item.truth_value)
    if item.evidence_quote:
        return norm(item.evidence_quote) in norm(chunk.text)
    return False


def first_hit_rank(item: GoldItem, chunks: list[Chunk]) -> int | None:
    """1-based rank of the first evidence-bearing chunk, or None."""
    return next((r for r, c in enumerate(chunks, 1) if is_gold_chunk(item, c)), None)


def grade_numeric(item: GoldItem, text: str) -> Grade:
    target = numbers.Value(item.truth_value or 0.0, False, True)
    ok = any(numbers.matches(target, v, rel=0.01) for v in numbers.extract(text))
    return Grade(ok, "numeric")


def grade_narrative(item: GoldItem, text: str, judge: LLM, model: str | None) -> Grade:
    prompt = (f"QUESTION: {item.question}\n\nREFERENCE: {item.reference}\n\nEVIDENCE: {item.evidence_quote}"
              f"\n\nCANDIDATE: {text}")
    result = judge.complete(prompt, system=SYSTEM_JUDGE, model=model)
    try:
        data = parse_json(result.text)
    except LLMError:
        return Grade(False, "judge", "unparseable judge output", (result,))
    return Grade(bool(data.get("correct")), "judge", str(data.get("reason", "")), (result,))


def grade(item: GoldItem, candidate: str, judge: LLM | None, judge_model: str | None) -> Grade:
    if item.expect == "abstain":
        return Grade(False, "abstain", "any answer to an unanswerable question is wrong")
    if not candidate.strip():
        return Grade(False, item.qtype, "no candidate answer")
    if item.qtype == "numeric":
        return grade_numeric(item, candidate)
    if judge is None:
        raise ValueError("narrative items need an LLM judge")
    return grade_narrative(item, candidate, judge, judge_model)


def audit_faithfulness(auditor: LLM, question: str, text: str, chunks: list[Chunk], model: str | None) -> tuple[float, int, tuple[LLMResult, ...]]:
    """Independent audit of the text a user would see: share of claims that pass verification."""
    if not text.strip() or not chunks:
        return 0.0, 0, ()
    draft = Draft(question, True, text, [Hit(c, 1.0, 1.0) for c in chunks])
    ver = verify(auditor, draft, model=model)
    return ver.support_ratio, len(ver.claims), tuple(ver.calls)
