"""Evaluation runners: retrieval ablation (free), end-to-end grid (resumable), calibration, router."""
from __future__ import annotations

import json
import logging
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .. import config
from ..abstain import DEFAULT_PENALTY, Policy, Signals, aurc, cross_validated_decisions, fit_policy
from ..llm import LLM, LLMError, QuotaExhausted
from ..pipeline import PRESETS, Engine
from ..router import Point, classify, fit_router
from .golden import GoldItem
from .grade import audit_faithfulness, first_hit_rank, grade

log = logging.getLogger(__name__)
RESULTS = config.EVAL_DIR / "results.jsonl"


def retrieval_ablation(engine: Engine, items: list[GoldItem], chunkings: tuple[str, ...], k: int = 10) -> list[dict]:
    answerable = [i for i in items if i.expect == "answer"]
    rows = []
    for chunking in chunkings:
        retr = engine.retriever(chunking)
        for mode in ("bm25", "dense", "hybrid"):
            for rerank in (False, True):
                for use_scope in (False, True):
                    ranks = []
                    for it in answerable:
                        hits = retr.search(it.question, k=k, mode=mode, rerank=rerank, use_scope=use_scope).hits
                        ranks.append(first_hit_rank(it, [h.chunk for h in hits]))
                    rows.append(_retrieval_row(chunking, mode, rerank, use_scope, ranks))
                    log.info("retrieval %s", rows[-1])
    return rows


def _retrieval_row(chunking: str, mode: str, rerank: bool, scope: bool, ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {
        "chunking": chunking, "mode": mode, "rerank": rerank, "scope_filter": scope, "n": len(ranks),
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "hit@10": sum(r is not None for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
    }


def _done(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as fh:
        return {(r["config"], r["id"]) for r in map(json.loads, fh)}


def run_e2e(engine: Engine, items: list[GoldItem], configs: list[str], judge: LLM, judge_model: str,
            audit: bool = True, path: Path | None = None, workers: int = 1) -> None:
    """Resumable and concurrent: (config, question) pairs already in results.jsonl are skipped.

    Items run on `workers` threads (LLM calls are I/O bound); the LLM client paces requests per model.
    A transient failure skips that item (a re-run picks it up); an exhausted daily quota stops the run.
    """
    path = path or RESULTS
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(path)
    write_lock = threading.Lock()
    for name in configs:
        cfg = PRESETS[name]
        retr = engine.retriever(cfg.chunking)  # build before the threads start
        todo = [it for it in items if (name, it.id) not in done]

        def work(it: GoldItem, name: str = name, cfg=cfg, retr=retr) -> None:
            record = _evaluate(engine, retr, name, cfg, it, judge, judge_model, audit)
            with write_lock, path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            log.info("%s %s answered=%s correct=%s", name, it.id, record["answered"], record["correct_if_answered"])

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(work, it): it for it in todo}
            for fut in as_completed(futures):
                try:
                    fut.result()
                except QuotaExhausted:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                except LLMError as exc:
                    log.warning("%s %s skipped (re-run to retry): %s", name, futures[fut].id, exc)


def _evaluate(engine: Engine, retr, name: str, cfg, it: GoldItem, judge: LLM, judge_model: str,
              audit: bool) -> dict:
    ans = engine.ask(it.question, cfg)
    g = grade(it, ans.candidate, judge, judge_model)
    chunks = [retr.index.chunks[retr.index.by_id[cid]] for cid in ans.sources if cid in retr.index.by_id]
    faith, n_claims, _ = (
        audit_faithfulness(judge, it.question, ans.text, chunks, judge_model) if audit and ans.answered
        else (None, 0, ())
    )
    tin, tout = ans.tokens
    return {
        "config": name, "id": it.id, "qtype": it.qtype, "route_type": classify(it.question),
        "expect": it.expect, "answered": ans.answered, "correct_if_answered": g.correct_if_answered,
        "grade_method": g.method, "grade_note": g.note, "candidate": ans.candidate, "shown": ans.text,
        "signals": asdict(ans.signals), "confidence": ans.confidence,
        "faithfulness": faith, "audited_claims": n_claims,
        "removed_claims": sum(not c.kept for c in ans.claims),
        "retrieval_rank": first_hit_rank(it, chunks) if it.expect == "answer" else None,
        "tokens_in": tin, "tokens_out": tout, "cost_usd": ans.cost_usd, "latency_s": ans.latency_s,
    }


def load_results(path: Path | None = None) -> list[dict]:
    path = path or RESULTS
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _signals(r: dict) -> Signals:
    return Signals(**r["signals"])


def apply_decisions(rows: list[dict], decisions: dict[tuple[str, str], bool]) -> list[dict]:
    """Override answer/abstain with out-of-fold calibrated decisions where available."""
    return [{**r, "answered": decisions[(r["config"], r["id"])]} if (r["config"], r["id"]) in decisions else r
            for r in rows]


def utility_of(r: dict, penalty: float = DEFAULT_PENALTY) -> float:
    if not r["answered"]:
        return 0.0
    return 1.0 if r["correct_if_answered"] else -penalty


def summarize(rows: list[dict], penalty: float = DEFAULT_PENALTY) -> list[dict]:
    out = []
    for name in sorted({r["config"] for r in rows}, key=list(PRESETS).index):
        rs = [r for r in rows if r["config"] == name]
        ans = [r for r in rs if r["expect"] == "answer"]
        una = [r for r in rs if r["expect"] == "abstain"]
        answered = [r for r in rs if r["answered"]]
        faith = [r["faithfulness"] for r in answered if r["faithfulness"] is not None]
        costs = [r["cost_usd"] for r in rs]
        out.append({
            "config": name, "n": len(rs),
            "accuracy_answerable": _mean([r["answered"] and r["correct_if_answered"] for r in ans]),
            "abstain_rate_unanswerable": _mean([not r["answered"] for r in una]),
            "coverage": _mean([r["answered"] for r in rs]),
            "selective_accuracy": _mean([r["correct_if_answered"] for r in answered]),
            "wrong_answer_rate": _mean([r["answered"] and not r["correct_if_answered"] for r in rs]),
            "faithfulness": _mean(faith),
            "utility_per_q": _mean([utility_of(r, penalty) for r in rs]),
            "tokens_per_q": _mean([r["tokens_in"] + r["tokens_out"] for r in rs]),
            "usd_per_q": None if any(c is None for c in costs) else _mean(costs),
            "latency_p50_s": statistics.median([r["latency_s"] for r in rs]) if rs else None,
        })
    return out


def _mean(xs: list) -> float | None:
    return sum(float(x) for x in xs) / len(xs) if xs else None


def calibrate(rows: list[dict], production: str = "verified",
              penalty: float = DEFAULT_PENALTY) -> tuple[Policy, dict, dict]:
    """Per verified config: out-of-fold decisions for reporting (no item judged by a policy that saw it).

    The production policy is fit on all rows of `production`.
    """
    decisions: dict[tuple[str, str], bool] = {}
    stats: dict[str, dict] = {}
    policy = Policy(penalty=penalty)
    for name in sorted({r["config"] for r in rows if PRESETS[r["config"]].verify}):
        rs = [r for r in rows if r["config"] == name and r["route_type"] != "temporal"]
        sig = [_signals(r) for r in rs]
        ok = [bool(r["candidate"]) and r["correct_if_answered"] for r in rs]
        fitted = fit_policy(sig, ok, penalty)
        oof = cross_validated_decisions(sig, ok, penalty)
        decisions.update({(r["config"], r["id"]): bool(r["candidate"]) and d for r, d in zip(rs, oof)})
        conf = [fitted.confidence(s) for s in sig]
        stats[name] = {"n": len(rs), "threshold": fitted.threshold, "aurc_in_sample": aurc(conf, ok)}
        if name == production:
            policy = fitted
    return policy, decisions, stats


def fit_cost_router(rows: list[dict], penalty: float = DEFAULT_PENALTY):
    by_type: dict[str, list[Point]] = {}
    for qtype in sorted({r["route_type"] for r in rows}):
        pts = []
        for name in sorted({r["config"] for r in rows}):
            rs = [r for r in rows if r["config"] == name and r["route_type"] == qtype]
            if rs:
                cost = _mean([r["tokens_in"] + r["tokens_out"] for r in rs])
                pts.append(Point(name, cost, _mean([utility_of(r, penalty) for r in rs])))
        by_type[qtype] = pts
    return fit_router(by_type), by_type
