import random

import pytest

from diligence_rag.abstain import (
    Policy,
    Signals,
    aurc,
    choose_threshold,
    cross_validated_decisions,
    fit_policy,
    risk_coverage,
    utility,
)
from diligence_rag.router import Point, Router, choose, classify, fit_router, pareto


def sig(ratio: float, dense: float = 0.8, answerable: bool = True, kept: int = 2) -> Signals:
    return Signals(dense, 0.0, answerable, ratio, kept)


def test_default_policy_gates_on_verified_share():
    p = Policy()
    assert p.should_answer(sig(0.6)) and not p.should_answer(sig(0.4))
    assert p.confidence(sig(1.0, answerable=False)) == 0.0
    assert p.confidence(sig(1.0, kept=0)) == 0.0


def test_utility_and_threshold_choice():
    conf = [0.9, 0.8, 0.3, 0.2]
    ok = [True, True, False, False]
    assert utility(conf, ok, 0.5, 3.0) == 2.0
    t, u = choose_threshold(conf, ok, 3.0)
    assert t == 0.8 and u == 2.0
    assert choose_threshold([0.5], [False], 3.0) == (1.01, 0.0)  # abstain on everything


def test_risk_coverage_and_aurc():
    pts = risk_coverage([0.9, 0.1], [True, False])
    assert pts == [(0.5, 0.0), (1.0, 0.5)]
    assert aurc([0.9, 0.1], [True, False]) == 0.25
    assert aurc([], []) == 0.0


def _data(n: int = 60):
    rng = random.Random(0)
    signals, ok = [], []
    for _ in range(n):
        good = rng.random() < 0.6
        signals.append(sig(rng.uniform(0.7, 1.0) if good else rng.uniform(0.0, 0.6), rng.uniform(0.5, 0.9)))
        ok.append(good)
    return signals, ok


def test_fit_policy_learns_separating_signal(tmp_path):
    signals, ok = _data()
    p = fit_policy(signals, ok)
    assert p.coef is not None
    assert p.confidence(sig(0.95)) > p.confidence(sig(0.1))
    p.save(tmp_path / "p.json")
    assert Policy.load(tmp_path / "p.json") == p
    assert Policy.load(tmp_path / "missing.json") == Policy()


def test_fit_policy_falls_back_with_one_class():
    p = fit_policy([sig(0.9), sig(0.8)], [True, True])
    assert p.coef is None


def test_cross_validated_decisions_cover_every_item():
    signals, ok = _data()
    d = cross_validated_decisions(signals, ok)
    assert len(d) == len(signals)
    assert sum(a and not b for a, b in zip(d, ok)) < sum(not b for b in ok)  # fewer wrong answers than no gate


def test_classify_question_types():
    assert classify("What was Apple's total revenue for fiscal year 2024?") == "numeric"
    assert classify("What changed in Tesla's risk factors since 2023?") == "temporal"
    assert classify("How does Nike describe its supply chain?") == "narrative"


def test_pareto_and_choose_with_tolerance():
    pts = [Point("naive", 100, 0.1), Point("mid", 200, 0.58), Point("best", 900, 0.6), Point("bad", 950, 0.2)]
    assert [p.config for p in pareto(pts)] == ["naive", "mid", "best"]
    assert choose(pts, tolerance=0.05).config == "mid"
    assert choose(pts, tolerance=0.0).config == "best"
    with pytest.raises(ValueError):
        choose([])


def test_router_roundtrip(tmp_path):
    r = fit_router({"numeric": [Point("naive", 1, 0.9), Point("verified", 5, 0.9)], "narrative": []})
    assert r.table == {"numeric": "naive"}
    assert r.route("What was Nike's revenue?") == "naive"
    assert r.route("Describe Nike's strategy") == "verified"
    r.save(tmp_path / "r.json")
    assert Router.load(tmp_path / "r.json") == r
    assert Router.load(tmp_path / "none.json").table == {}
