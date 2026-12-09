"""Claim-level verification with deterministic anchors.

The LLM splits the draft into atomic claims and proposes a verbatim supporting quote
for each. We then *check the checker*: a claim survives only if (1) its citations exist,
(2) the quote really occurs in a cited source, and (3) every figure in the claim is
grounded in a cited source (scale-aware). Anything else is removed from the answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import numbers
from .generate import Draft, format_sources
from .llm import LLM, LLMError, LLMResult, parse_json

SYSTEM_VERIFY = """You audit an analyst's answer against its numbered sources.
Split the answer into atomic factual claims (exactly one fact each, self-contained, keep company and year).
For each claim return:
- "claim": the claim sentence
- "sources": list of integer source numbers cited for it (e.g. [1, 3])
- "verdict": "supported" if the cited sources state it, "partial" if only part is stated, otherwise "unsupported"
- "quote": the shortest span copied VERBATIM from one cited source that supports the claim ("" if unsupported)
Reply with JSON only: {"claims": [{"claim": "...", "sources": [1], "verdict": "...", "quote": "..."}]}"""

MIN_QUOTE_CHARS = 12
MIN_FIGURE_QUOTE_CHARS = 3  # a table cell like "3,219" is valid evidence for a figure
VERDICTS = ("supported", "partial", "unsupported")
ELISION = re.compile(r"\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…")
SOURCE_LABEL = re.compile(r"^\[?\s*S?\s*(\d+)\s*\]?$", re.IGNORECASE)


@dataclass(frozen=True)
class Claim:
    text: str
    sources: tuple[int, ...]
    verdict: str
    quote: str
    reason: str = ""

    @property
    def kept(self) -> bool:
        return self.verdict == "supported"


@dataclass(frozen=True)
class Verification:
    claims: list[Claim]
    calls: list[LLMResult] = field(default_factory=list)

    @property
    def support_ratio(self) -> float:
        return sum(c.kept for c in self.claims) / len(self.claims) if self.claims else 0.0

    @property
    def final_text(self) -> str:
        return " ".join(
            f"{c.text.rstrip()} {''.join(f'[S{s}]' for s in c.sources)}" for c in self.claims if c.kept
        ).strip()


def norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9%$.]+", " ", text).strip(" .")


def parse_sources(raw_sources) -> tuple[int, ...] | None:
    """Source ids as ints; accepts 1, "1", "S1" and "[S1]" (the labels the prompt shows). None if any is invalid."""
    ids = []
    for s in raw_sources or []:
        m = SOURCE_LABEL.match(str(s).strip()) if not isinstance(s, bool) else None
        if not m:
            return None
        ids.append(int(m.group(1)))
    return tuple(ids)


def quote_found(quote: str, cited: str) -> bool:
    """Every part of the quote (split on elisions like "[...]") occurs verbatim, modulo case and punctuation.

    Prose needs at least MIN_QUOTE_CHARS; a quote that is just a figure may be shorter but must then
    match as a whole token, so "1,234" does not match inside "21,234".
    """
    parts = [norm(p) for p in ELISION.split(quote)]
    parts = [p for p in parts if p]
    if not parts:
        return False
    target = norm(cited)
    total = sum(len(p) for p in parts)
    has_digit = any(ch.isdigit() for p in parts for ch in p)
    if total < (MIN_FIGURE_QUOTE_CHARS if has_digit else MIN_QUOTE_CHARS):
        return False
    if total < MIN_QUOTE_CHARS:  # short figure: whole-token match only
        return all(re.search(rf"(?<![0-9a-z]){re.escape(p)}(?![0-9a-z])", target) for p in parts)
    return all(p in target for p in parts)


def audit(raw: dict, source_texts: list[str]) -> Claim:
    """Apply the deterministic checks to one LLM-proposed claim."""
    text = str(raw.get("claim", "")).strip()
    verdict = str(raw.get("verdict", "unsupported")).lower()
    verdict = verdict if verdict in VERDICTS else "unsupported"
    quote = str(raw.get("quote", "")).strip()
    ids = parse_sources(raw.get("sources")) or ()
    if not ids or any(i < 1 or i > len(source_texts) for i in ids):
        return Claim(text, ids, "unsupported", quote, "bad_citation")
    if verdict == "unsupported":
        return Claim(text, ids, verdict, quote, "judged_unsupported")
    cited = "\n".join(source_texts[i - 1] for i in ids)
    if not quote_found(quote, cited):
        return Claim(text, ids, "unsupported", quote, "quote_not_found")
    missing = numbers.ungrounded(text, cited)
    if missing:
        return Claim(text, ids, "unsupported", quote, f"number_not_in_source:{missing[0].amount:g}")
    return Claim(text, ids, verdict, quote, "")


def verify(llm: LLM, draft: Draft, model: str | None = None) -> Verification:
    if not draft.answerable:
        return Verification([])
    sources = [h.chunk.text for h in draft.sources]
    prompt = f"SOURCES\n\n{format_sources(draft.sources)}\n\nANSWER TO AUDIT:\n{draft.text}"
    result = llm.complete(prompt, system=SYSTEM_VERIFY, model=model)
    try:
        data = parse_json(result.text)
    except LLMError:
        return Verification([], [result])
    raw_claims = data.get("claims", []) if isinstance(data, dict) else []
    claims = [audit(c, sources) for c in raw_claims if isinstance(c, dict) and c.get("claim")]
    return Verification(claims, [result])
