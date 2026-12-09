"""Paired bootstrap over questions: how much of a gap between pipelines is signal, how much is noise.

Questions are resampled with replacement and every pipeline is scored on the same resample, so the
interval for a difference accounts for the questions being shared (a paired comparison).
"""
from __future__ import annotations

import random

from .run import summarize

METRICS = ("utility_per_q", "wrong_answer_rate", "accuracy_answerable", "faithfulness")


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def paired_bootstrap(rows: list[dict], reference: str, metrics: tuple[str, ...] = METRICS,
                     n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> list[dict]:
    """Per config and metric: point estimate, CI, and CI of (config - reference)."""
    by_id: dict[str, list[dict]] = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    ids = sorted(by_id)
    point = {s["config"]: s for s in summarize(rows)}
    draws: dict[tuple[str, str], list[float]] = {}
    diffs: dict[tuple[str, str], list[float]] = {}
    rng = random.Random(seed)
    for _ in range(n_boot):
        sample = [r for i in rng.choices(ids, k=len(ids)) for r in by_id[i]]
        summ = {s["config"]: s for s in summarize(sample)}
        for cfg, s in summ.items():
            for m in metrics:
                if s[m] is None:
                    continue
                draws.setdefault((cfg, m), []).append(s[m])
                ref = summ.get(reference, {}).get(m)
                if ref is not None:
                    diffs.setdefault((cfg, m), []).append(s[m] - ref)
    out = []
    for cfg, s in point.items():
        row: dict = {"config": cfg}
        for m in metrics:
            d, dd = draws.get((cfg, m), []), diffs.get((cfg, m), [])
            row[m] = s[m]
            row[f"{m}_ci"] = (_percentile(d, alpha / 2), _percentile(d, 1 - alpha / 2)) if d else None
            row[f"{m}_diff_ci"] = (_percentile(dd, alpha / 2), _percentile(dd, 1 - alpha / 2)) if dd else None
        out.append(row)
    return out


def ci_table(boot: list[dict], reference: str) -> str:
    def ci(v, c):
        return "n/a" if v is None or c is None else f"{v:.1%} [{c[0]:.1%}, {c[1]:.1%}]"

    def diff(c):
        if c is None:
            return "n/a"
        sig = " *" if c[0] > 0 or c[1] < 0 else ""
        return f"[{c[0]:+.3f}, {c[1]:+.3f}]{sig}"

    head = (f"| config | utility / q [95% CI] | Δ utility vs {reference} [95% CI] | wrong-answer rate [95% CI] "
            f"| faithfulness [95% CI] | Δ faithfulness vs {reference} [95% CI] |\n|---|---|---|---|---|---|\n")
    lines = [
        f"| {b['config']} | {b['utility_per_q']:.3f} [{b['utility_per_q_ci'][0]:.3f}, {b['utility_per_q_ci'][1]:.3f}] "
        f"| {'reference' if b['config'] == reference else diff(b['utility_per_q_diff_ci'])} "
        f"| {ci(b['wrong_answer_rate'], b['wrong_answer_rate_ci'])} | {ci(b['faithfulness'], b['faithfulness_ci'])} "
        f"| {'reference' if b['config'] == reference else diff(b['faithfulness_diff_ci'])} |"
        for b in boot
    ]
    return head + "\n".join(lines)
