"""Command line: python -m diligence_rag <command>."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config

POLICY = config.EVAL_DIR / "policy.json"
ROUTER = config.EVAL_DIR / "router.json"
GOLDEN = config.EVAL_DIR / "golden.jsonl"


def _engine(with_llm: bool = True):
    from .abstain import Policy
    from .embed import FastEmbedEmbedder, FastEmbedReranker
    from .llm import GeminiLLM
    from .pipeline import Engine

    llm = GeminiLLM() if with_llm else None
    return Engine(llm, FastEmbedEmbedder(), FastEmbedReranker(), Policy.load(POLICY))


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def cmd_fetch(args) -> None:
    from .edgar import fetch_all

    filings = fetch_all(n=args.years)
    print(f"{len(filings)} filings cached under {config.RAW_DIR}")


def cmd_build(args) -> None:
    from .chunk import STRATEGIES
    from .edgar import load_local_filings
    from .embed import FastEmbedEmbedder
    from .index import Index, chunk_corpus, index_dir

    filings = load_local_filings()
    if not filings:
        sys.exit("No filings on disk. Run: python -m diligence_rag fetch")
    embedder = FastEmbedEmbedder()
    for strategy in args.strategies or STRATEGIES:
        chunks = chunk_corpus(filings, strategy)
        Index.build(chunks, embedder).save(index_dir(strategy))
        print(f"{strategy}: {len(chunks)} chunks from {len(filings)} filings")


def cmd_ask(args) -> None:
    from .pipeline import PRESETS
    from .router import Router

    engine = _engine()
    name = args.config or Router.load(ROUTER).route(args.question)
    ans = engine.ask(args.question, PRESETS[name])
    print(f"[pipeline: {name} | route: {ans.route} | confidence {ans.confidence:.2f}]\n")
    print(ans.text if ans.answered else "Not enough evidence in the indexed filings to answer reliably.")
    kept = [c for c in ans.claims if c.kept]
    if kept and ans.answered:
        print("\nEvidence (verbatim, checked against the cited source):")
        for c in kept:
            print(f"  {''.join(f'[S{s}]' for s in c.sources)} \"{c.quote}\"")
    removed = [c for c in ans.claims if not c.kept]
    if removed:
        print("\nRemoved by verification:")
        for c in removed:
            print(f"  - {c.text}  ({c.reason})")
    print("\nSources:", ", ".join(f"[S{i}] {cid}" for i, cid in enumerate(ans.sources, 1)))


def cmd_golden(args) -> None:
    from .evaluation import golden
    from .index import Index, index_dir
    from .llm import GeminiLLM

    index = Index.load(index_dir("section"))
    # Question writing uses the large model: weak questions make the whole evaluation weak.
    llm = GeminiLLM(default_model=config.model_judge()) if args.narrative else None
    items = golden.build(index, llm, n_narrative=args.narrative)
    golden.save(items, GOLDEN)
    counts = {q: sum(i.qtype == q for i in items) for q in ("numeric", "narrative", "unanswerable")}
    print(f"{len(items)} golden items -> {GOLDEN}: {counts}")


def cmd_retrieval_eval(args) -> None:
    from .chunk import STRATEGIES
    from .evaluation import golden, run

    rows = run.retrieval_ablation(_engine(with_llm=False), golden.load(GOLDEN), STRATEGIES)
    _dump(rows, config.EVAL_DIR / "retrieval.json")
    best = max(rows, key=lambda r: r["hit@5"])
    print(f"{len(rows)} retrieval configurations; best hit@5 {best['hit@5']:.0%}: {best}")


def cmd_eval(args) -> None:
    from .evaluation import golden, run

    engine = _engine()
    items = golden.load(GOLDEN)[: args.limit or None]
    run.run_e2e(engine, items, args.configs, engine.llm, config.model_judge(), audit=not args.no_audit,
                workers=config.eval_workers())
    print(f"results -> {run.RESULTS}")


def cmd_calibrate(args) -> None:
    from .evaluation import run

    rows = run.load_results()
    policy, decisions, stats = run.calibrate(rows)
    policy.save(POLICY)
    router, points = run.fit_cost_router(run.apply_decisions(rows, decisions))
    router.save(ROUTER)
    _dump({"calibration": stats, "router": router.table,
           "points": {k: [p.__dict__ for p in v] for k, v in points.items()}}, config.EVAL_DIR / "calibration.json")
    print(f"policy -> {POLICY} (threshold {policy.threshold:.2f}); router -> {ROUTER}: {router.table}")


def cmd_temporal_eval(args) -> None:
    from .embed import FastEmbedEmbedder
    from .evaluation import temporal_eval
    from .index import Index, index_dir

    index = Index.load(index_dir("section"))
    embedder = FastEmbedEmbedder()
    latest = [(t, index.years(t)[-1]) for t in sorted(index.companies())]
    pairs = [(t, *index.years(t)[-2:]) for t in sorted(index.companies()) if len(index.years(t)) >= 2]
    out = {"synthetic": temporal_eval.synthetic(embedder, latest), "real": temporal_eval.real_changes(embedder, pairs)}
    _dump(out, config.EVAL_DIR / "temporal.json")
    print(f"temporal eval -> {config.EVAL_DIR / 'temporal.json'}")


def cmd_diff(args) -> None:
    from .pipeline import PRESETS

    engine = _engine()
    q = args.question or f"What changed in {args.ticker}'s risk factors between FY{args.year_a} and FY{args.year_b}?"
    ans = engine.ask(q, PRESETS["verified"])
    print(ans.text or "No verified changes to report.")


def cmd_report(args) -> None:
    from .evaluation.build_report import build_report

    path = build_report()
    print(f"report -> {path}")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="diligence_rag", description="Evidence-verified due-diligence RAG over 10-Ks")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch", help="download 10-K filings + XBRL facts from SEC EDGAR")
    s.add_argument("--years", type=int, default=config.FILINGS_PER_COMPANY)
    s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("build", help="chunk + embed + index (all chunking strategies)")
    s.add_argument("--strategies", nargs="*")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("ask", help="ask a question")
    s.add_argument("question")
    s.add_argument("--config", choices=["naive", "hybrid", "hybrid_rerank", "verified", "verified_large"])
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("diff", help="what changed in a company's risk factors between two years")
    s.add_argument("ticker")
    s.add_argument("year_a", type=int)
    s.add_argument("year_b", type=int)
    s.add_argument("--question")
    s.set_defaults(fn=cmd_diff)
    s = sub.add_parser("golden", help="build the golden evaluation set")
    s.add_argument("--narrative", type=int, default=30, help="LLM-proposed narrative questions (0 = none)")
    s.set_defaults(fn=cmd_golden)
    sub.add_parser("retrieval-eval", help="retrieval ablation grid (no LLM calls)").set_defaults(fn=cmd_retrieval_eval)
    s = sub.add_parser("eval", help="end-to-end evaluation (resumable)")
    s.add_argument("--configs", nargs="+", default=["naive", "hybrid_rerank", "verified", "verified_large"])
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--no-audit", action="store_true")
    s.set_defaults(fn=cmd_eval)
    sub.add_parser("calibrate", help="fit abstention policy + cost router").set_defaults(fn=cmd_calibrate)
    sub.add_parser("temporal-eval", help="synthetic + real diff evaluation").set_defaults(fn=cmd_temporal_eval)
    sub.add_parser("report", help="write reports/EVAL_REPORT.md").set_defaults(fn=cmd_report)
    args = p.parse_args(argv)
    args.fn(args)
