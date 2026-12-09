"""Grounded answer generation: numbered sources in, cited JSON answer out."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM, LLMError, LLMResult, parse_json
from .retrieve import Hit

SYSTEM_ANSWER = """You are a due-diligence analyst reading SEC 10-K filings.
Answer ONLY from the numbered sources. Never use outside knowledge.
Every sentence must end with the citation(s) it relies on, like [S2] or [S1][S3].
Keep the company and fiscal year explicit. Prefer exact figures as written in the sources.
If the sources do not contain what is needed, set "answerable" to false and "answer" to "".
Reply with JSON only: {"answerable": true or false, "answer": "..."}"""

# Analyst conventions for metrics that filings report on several lines. Added after error analysis showed
# the model picking consolidated net income (incl. noncontrolling interests) where analysts mean the EPS line.
CONVENTIONS = {
    re.compile(r"\bnet (income|earnings|profit)\b", re.IGNORECASE): (
        "Convention: 'net income' means net income attributable to the company's shareholders (the line EPS "
        "is based on), excluding noncontrolling interests. If a source shows both, report the attributable "
        "figure and name the line item."
    ),
}


def conventions_for(question: str) -> str:
    return "\n".join(text for pattern, text in CONVENTIONS.items() if pattern.search(question))


@dataclass(frozen=True)
class Draft:
    question: str
    answerable: bool
    text: str
    sources: list[Hit]
    calls: list[LLMResult] = field(default_factory=list)


def format_sources(hits: list[Hit], max_chars: int = 2500) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        blocks.append(f"[S{n}] {h.chunk.company} | {h.chunk.label}\n{h.chunk.text[:max_chars]}")
    return "\n\n".join(blocks)


def draft_answer(llm: LLM, question: str, hits: list[Hit], model: str | None = None) -> Draft:
    if not hits:
        return Draft(question, False, "", hits)
    prompt = f"SOURCES\n\n{format_sources(hits)}\n\nQUESTION: {question}"
    if conv := conventions_for(question):
        prompt += f"\n\n{conv}"
    result = llm.complete(prompt, system=SYSTEM_ANSWER, model=model)
    try:
        data = parse_json(result.text)
    except LLMError:
        return Draft(question, False, "", hits, [result])
    text = str(data.get("answer", "")).strip()
    answerable = bool(data.get("answerable")) and bool(text)
    return Draft(question, answerable, text if answerable else "", hits, [result])
