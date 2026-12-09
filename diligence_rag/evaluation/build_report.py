"""Assemble reports/EVAL_REPORT.md from whatever evaluation outputs exist."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .. import config
from ..abstain import risk_coverage
from ..router import Point
from . import run
from .report import md_table, pareto_chart, retrieval_chart, risk_coverage_chart
from .stats import ci_table, paired_bootstrap

REFERENCE = "hybrid_rerank"  # strongest unverified pipeline: the bar verification has to clear


def _load(name: str):
    path = config.EVAL_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _golden_counts() -> str:
    path = config.EVAL_DIR / "golden.jsonl"
    if not path.exists():
        return "Golden set not built yet."
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by = {}
    for it in items:
        by[(it["qtype"], it["origin"])] = by.get((it["qtype"], it["origin"]), 0) + 1
    rows = [{"type": q, "ground truth from": o, "n": n} for (q, o), n in sorted(by.items())]
    return md_table(rows, ["type", "ground truth from", "n"])


def _retrieval_section(out: Path) -> list[str]:
    rows = _load("retrieval.json")
    if not rows:
        return []
    retrieval_chart(rows, out / "retrieval.png")
    top = sorted(rows, key=lambda r: (-r["hit@5"], -r["mrr@10"]))
    cols = ["chunking", "mode", "rerank", "scope_filter", "hit@1", "hit@5", "mrr@10"]
    return ["## Retrieval ablation (no LLM involved)", "", "![retrieval](retrieval.png)", "",
            md_table(top, cols), ""]


def _e2e_section(out: Path) -> list[str]:
    rows = run.load_results()
    if not rows:
        return []
    cal = _load("calibration.json") or {}
    _, decisions, _ = run.calibrate(rows)
    calibrated = run.apply_decisions(rows, decisions)
    cols = ["config", "n", "accuracy_answerable", "abstain_rate_unanswerable", "wrong_answer_rate",
            "selective_accuracy", "faithfulness", "utility_per_q", "tokens_per_q", "usd_per_q", "latency_p50_s"]
    lines = ["## End-to-end results", "",
             "Before calibration (default gate: answer if at least half the claims verify):", "",
             md_table(run.summarize(rows), cols), "",
             "After calibrated abstention (out-of-fold decisions, so no question is judged by a policy fit on it):",
             "", md_table(run.summarize(calibrated), cols), "",
             "USD columns appear only when `PRICE_<model>` is set in `.env`; prices are never guessed.", "",
             "### How much of this is noise?", "",
             "Paired bootstrap over questions (1,000 resamples, every pipeline scored on the same resample), "
             "calibrated decisions. `*` marks a difference whose 95% interval excludes zero.", "",
             ci_table(paired_bootstrap(calibrated, REFERENCE), REFERENCE), ""]
    pts = [Point(r["config"], r["tokens_per_q"], r["utility_per_q"]) for r in run.summarize(calibrated)]
    pareto_chart(pts, out / "pareto.png", "Cost vs utility: the Pareto frontier")
    lines += ["![pareto](pareto.png)", ""]
    curves = {}
    for name in ("verified_large", "verified", "naive"):
        rs = [r for r in rows if r["config"] == name]
        if rs:
            curves[name] = risk_coverage([r["confidence"] for r in rs],
                                         [bool(r["candidate"]) and r["correct_if_answered"] for r in rs])
    if curves:
        risk_coverage_chart(curves, out / "risk_coverage.png")
        lines += ["![risk coverage](risk_coverage.png)", ""]
    if cal:
        lines += ["### Router (learned from these results)", "", "```json",
                  json.dumps({"router": cal.get("router"), "calibration": cal.get("calibration")}, indent=2),
                  "```", ""]
    return lines


def _temporal_section() -> list[str]:
    t = _load("temporal.json")
    if not t:
        return []
    syn = t.get("synthetic", [])
    keys = [k for k in (syn[0] if syn else {}) if k.endswith(("precision", "recall"))]
    mean = {k: sum(r[k] for r in syn) / len(syn) for k in keys} if syn else {}
    return ["## Temporal diff (Risk Factors, year over year)", "",
            f"Synthetic edits on {len(syn)} real sections (known ground truth):", "",
            md_table([mean], keys) if mean else "n/a", "",
            "Real year-over-year changes detected:", "",
            md_table(t.get("real", []), ["ticker", "from", "to", "paragraphs_to", "unchanged", "modified", "new", "removed"]),
            ""]


def build_report() -> Path:
    out = config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DiligenceRAG evaluation report", "",
        f"Generated {date.today().isoformat()}. Small model: `{config.model_small()}`, "
        f"large model (also judge/auditor): `{config.model_large()}`.", "",
        "## Golden set", "", _golden_counts(), "",
        *_retrieval_section(out), *_e2e_section(out), *_temporal_section(),
        "## How to read this", "",
        "- **utility_per_q**: +1 correct answer, -3 wrong answer, 0 abstention (a wrong figure in a diligence memo "
        "costs more than a gap).",
        "- **faithfulness**: share of claims in the shown answer that an independent audit (large model + "
        "deterministic quote and number checks) could trace to the cited source.",
        "- Narrative answers are graded by an LLM judge; numeric answers and abstentions are graded "
        "deterministically against SEC XBRL data.",
    ]
    path = out / "EVAL_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
