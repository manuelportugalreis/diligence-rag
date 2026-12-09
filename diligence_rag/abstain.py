"""Calibrated abstention (selective answering).

A wrong answer in due diligence costs more than "I don't know". We learn
P(answer is correct | evidence signals) on the eval set and pick the threshold that
maximises utility = +1 per correct answer, -PENALTY per wrong answer, 0 per abstention.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_PENALTY = 3.0  # one wrong answer erases three right ones


@dataclass(frozen=True)
class Signals:
    top_dense: float
    top_rerank: float
    answerable: bool
    support_ratio: float
    kept_claims: int

    def vector(self) -> list[float]:
        return [
            self.top_dense, self.top_rerank, float(self.answerable),
            self.support_ratio, math.log1p(self.kept_claims),
        ]


@dataclass(frozen=True)
class Policy:
    coef: tuple[float, ...] | None = None
    intercept: float = 0.0
    threshold: float = 0.5
    penalty: float = DEFAULT_PENALTY

    def confidence(self, s: Signals) -> float:
        if not s.answerable or s.kept_claims == 0:
            return 0.0
        if self.coef is None:  # uncalibrated fallback: share of verified claims
            return s.support_ratio
        z = self.intercept + sum(w * x for w, x in zip(self.coef, s.vector()))
        return 1.0 / (1.0 + math.exp(-z))

    def should_answer(self, s: Signals) -> bool:
        return self.confidence(s) >= self.threshold

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Policy:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        coef = tuple(data["coef"]) if data.get("coef") is not None else None
        return cls(coef, data["intercept"], data["threshold"], data["penalty"])


def utility(conf: list[float], correct: list[bool], threshold: float, penalty: float) -> float:
    return sum((1.0 if ok else -penalty) for c, ok in zip(conf, correct) if c >= threshold)


def choose_threshold(conf: list[float], correct: list[bool], penalty: float) -> tuple[float, float]:
    """Threshold maximising total utility; candidates are the observed confidences."""
    best = (1.01, 0.0)  # abstain on everything
    for t in sorted(set(conf)):
        u = utility(conf, correct, t, penalty)
        if u > best[1]:
            best = (t, u)
    return best


def risk_coverage(conf: list[float], correct: list[bool]) -> list[tuple[float, float]]:
    """(coverage, error rate among answered) as the threshold sweeps from strict to lax."""
    order = sorted(range(len(conf)), key=lambda i: -conf[i])
    points, wrong = [], 0
    for n, i in enumerate(order, 1):
        wrong += not correct[i]
        points.append((n / len(conf), wrong / n))
    return points


def aurc(conf: list[float], correct: list[bool]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    pts = risk_coverage(conf, correct)
    return sum(risk for _, risk in pts) / len(pts) if pts else 0.0


def cross_validated_decisions(signals: list[Signals], correct: list[bool], penalty: float = DEFAULT_PENALTY,
                              folds: int = 5, seed: int = 0) -> list[bool]:
    """Out-of-fold answer/abstain decisions: each item is judged by a policy that never saw it."""
    import random

    order = list(range(len(signals)))
    random.Random(seed).shuffle(order)
    decisions = [False] * len(signals)
    for f in range(folds):
        test = set(order[f::folds])
        train = [i for i in order if i not in test]
        policy = fit_policy([signals[i] for i in train], [correct[i] for i in train], penalty)
        for i in test:
            decisions[i] = policy.should_answer(signals[i])
    return decisions


def fit_policy(signals: list[Signals], correct: list[bool], penalty: float = DEFAULT_PENALTY) -> Policy:
    """Logistic model with cross-validated confidences, so the threshold is not tuned on fitted data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    X = [s.vector() for s in signals]
    y = [int(c) for c in correct]
    if len(set(y)) < 2 or min(y.count(0), y.count(1)) < 3:
        fallback = Policy(penalty=penalty)
        t, _ = choose_threshold([fallback.confidence(s) for s in signals], correct, penalty)
        return Policy(None, 0.0, t, penalty)
    model = LogisticRegression(C=1.0, max_iter=1000)
    folds = min(5, y.count(0), y.count(1))
    cv_conf = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    gate = [0.0 if (not s.answerable or s.kept_claims == 0) else float(c) for s, c in zip(signals, cv_conf)]
    threshold, _ = choose_threshold(gate, correct, penalty)
    model.fit(X, y)
    return Policy(tuple(float(w) for w in model.coef_[0]), float(model.intercept_[0]), threshold, penalty)
