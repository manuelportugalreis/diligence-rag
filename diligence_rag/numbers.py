"""Scale-aware number extraction and matching ("$391.0 billion" == "391,035" in a $-millions table)."""
from __future__ import annotations

import re
from dataclasses import dataclass

NUM_RE = re.compile(
    r"(?<![\w.])\$?\(?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\)?\s*"
    r"(trillion|billion|bn|million|mn|thousand|percent|%)?",
    re.IGNORECASE,
)
SCALE = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3}
IMPLICIT_SCALES = (1.0, 1e3, 1e6, 1e9)  # filings state tables "in millions/thousands"


@dataclass(frozen=True)
class Value:
    amount: float
    percent: bool
    explicit_scale: bool


def is_year(token: str, has_decimal: bool, has_comma: bool) -> bool:
    return not has_decimal and not has_comma and len(token) == 4 and 1990 <= int(token) <= 2035


def extract(text: str) -> list[Value]:
    out = []
    for m in NUM_RE.finditer(text):
        whole, frac, unit = m.group(1), m.group(2) or "", (m.group(3) or "").lower()
        if not unit and is_year(whole, bool(frac), "," in whole):
            continue
        amount = float(whole.replace(",", "") + frac)
        if unit in ("percent", "%"):
            out.append(Value(amount, True, True))
        else:
            out.append(Value(amount * SCALE.get(unit, 1.0), False, bool(unit)))
    return out


def close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def matches(claim: Value, source: Value, rel: float = 0.005) -> bool:
    if claim.percent or source.percent:
        return claim.percent == source.percent and close(claim.amount, source.amount, rel)
    if source.explicit_scale:
        return close(claim.amount, source.amount, rel)
    return any(close(claim.amount, source.amount * s, rel) for s in IMPLICIT_SCALES)


def ungrounded(claim_text: str, source_text: str) -> list[Value]:
    """Numbers in the claim that no number in the source supports (small counts ignored)."""
    src = extract(source_text)
    return [
        v for v in extract(claim_text)
        if not (not v.percent and not v.explicit_scale and v.amount < 10)
        and not any(matches(v, s) for s in src)
    ]
