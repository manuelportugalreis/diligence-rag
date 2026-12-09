"""Cost-aware router: per question type, the cheapest pipeline that is close enough to the best.

The choice is learned from eval results, not guessed: for each type we keep the
configurations on the cost/utility Pareto frontier and pick the cheapest one whose
utility is within `tolerance` of the best.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

NUMERIC_RE = re.compile(
    r"\b(how much|how many|what (was|were) .*(revenue|sales|income|earnings|eps|cash|debt|margin|expense)s?|"
    r"total (net )?(revenue|sales)|net income|operating income|amount)\b", re.I,
)
TEMPORAL_RE = re.compile(r"\b(chang\w*|new risk|added|removed|evolv\w*|compared to|versus|vs\.?)\b", re.I)
QTYPES = ("numeric", "temporal", "narrative")


def classify(question: str) -> str:
    if TEMPORAL_RE.search(question):
        return "temporal"
    if NUMERIC_RE.search(question):
        return "numeric"
    return "narrative"


@dataclass(frozen=True)
class Point:
    config: str
    cost: float  # mean tokens (or USD) per question
    utility: float  # mean utility per question


def pareto(points: list[Point]) -> list[Point]:
    """Points not dominated by any other (cheaper-or-equal AND better-or-equal, one strictly)."""
    front = [
        p for p in points
        if not any(
            q.cost <= p.cost and q.utility >= p.utility and (q.cost < p.cost or q.utility > p.utility)
            for q in points
        )
    ]
    return sorted(front, key=lambda p: p.cost)


def choose(points: list[Point], tolerance: float = 0.05) -> Point:
    if not points:
        raise ValueError("no configurations to choose from")
    best = max(p.utility for p in points)
    margin = tolerance * max(abs(best), 1e-9)
    eligible = [p for p in pareto(points) if p.utility >= best - margin]
    return min(eligible, key=lambda p: p.cost)


@dataclass(frozen=True)
class Router:
    table: dict[str, str]
    default: str = "verified"

    def route(self, question: str) -> str:
        return self.table.get(classify(question), self.default)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"table": self.table, "default": self.default}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Router:
        if not path.exists():
            return cls({})
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["table"], data.get("default", "verified"))


def fit_router(points_by_type: dict[str, list[Point]], tolerance: float = 0.05) -> Router:
    return Router({qtype: choose(pts, tolerance).config for qtype, pts in points_by_type.items() if pts})
