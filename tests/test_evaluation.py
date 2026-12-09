import json
import random

import pytest
from test_temporal_pipeline import scripted

from diligence_rag import config
from diligence_rag.edgar import Filing
from diligence_rag.evaluation import build_report, golden, run
from diligence_rag.evaluation.golden import SYSTEM_QGEN, GoldItem
from diligence_rag.evaluation.grade import SYSTEM_JUDGE, audit_faithfulness, first_hit_rank, grade
from diligence_rag.llm import FakeLLM
from diligence_rag.pipeline import Engine

FILING = Filing("ACME", "Acme Corp", 1, "0000-2024", "10-K", "2024-12-31", "2025-02-15", "x.htm")


def facts(val: float = 1_234e6) -> dict:
    rows = [
        {"start": "2024-01-01", "end": "2024-12-31", "val": val, "accn": "0000-2024"},
        {"start": "2023-01-01", "end": "2023-12-31", "val": 1_100e6, "accn": "0000-2024"},  # comparative
        {"start": "2024-10-01", "end": "2024-12-31", "val": 300e6, "accn": "0000-2024"},  # quarter
    ]
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


def test_xbrl_value_picks_annual_current_period():
    assert golden.xbrl_value(facts(), FILING, golden.REVENUE_TAGS) == 1_234e6
    assert golden.xbrl_value(facts(), FILING, golden.NET_INCOME_TAGS) is None


def test_numeric_items_require_value_in_indexed_text(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FACTS_DIR", tmp_path / "facts")
    (tmp_path / "facts").mkdir()
    (tmp_path / "facts" / "ACME.json").write_text(json.dumps(facts()), encoding="utf-8")
    items = golden.numeric_items(corpus["index"], [FILING])
    assert [i.id for i in items] == ["num-ACME-2024-revenue"] and items[0].truth_value == 1_234e6
    (tmp_path / "facts" / "ACME.json").write_text(json.dumps(facts(9_999e6)), encoding="utf-8")
    assert golden.numeric_items(corpus["index"], [FILING]) == []  # not stated in the narrative sections


def test_unanswerable_items_are_really_absent(corpus):
    items = golden.unanswerable_items(corpus["index"], random.Random(0))
    kinds = {i.meta["kind"] for i in items}
    assert kinds == {"year_out_of_corpus", "company_out_of_corpus", "absent_detail"}
    assert all(i.expect == "abstain" for i in items)


def test_false_premise_items_name_a_line_absent_from_that_filing(corpus):
    index = corpus["index"]
    tickers = sorted(index.companies())
    premises = {tickers[0]: ("theme parks", ("theme park",)), tickers[-1]: ("widget", ("widget",))}
    items = golden.false_premise_items(index, random.Random(0), premises)
    assert items and len({i.ticker for i in items}) == len(items)  # one per company
    for it in items:
        text = " ".join(c.text.lower() for c in index.chunks if c.ticker == it.ticker and c.fiscal_year == it.year)
        assert it.expect == "abstain" and it.meta["kind"] == "false_premise"
        assert not any(k in text for k in it.meta["keywords"])


def test_narrative_items_reject_invented_evidence(corpus):
    def qgen(prompt, system):
        assert system == SYSTEM_QGEN
        if "Taiwan" in prompt:
            quote = "We depend on a single supplier in Taiwan for the advanced chips used in our widgets"
        else:
            quote = "this sentence does not exist anywhere in the filing at all"
        return json.dumps({"question": "Which supplier risk does Acme flag for FY2024?", "reference_answer": "Taiwan chips.",
                           "evidence_quote": quote})

    items = golden.narrative_items(FakeLLM(qgen), corpus["index"], random.Random(0), n=10)
    assert items and all("Taiwan" in i.evidence_quote for i in items)


def test_golden_save_load(tmp_path):
    item = GoldItem("a", "numeric", "q?", "answer", "ACME", 2024, 1.0, origin="xbrl")
    golden.save([item], tmp_path / "g.jsonl")
    assert golden.load(tmp_path / "g.jsonl") == [item]
    with pytest.raises(FileNotFoundError):
        golden.load(tmp_path / "none.jsonl")


NUM = GoldItem("n", "numeric", "Revenue?", "answer", "ACME", 2024, 1_234e6)
NAR = GoldItem("t", "narrative", "Supplier?", "answer", "ACME", 2024, evidence_quote="single supplier in Taiwan",
               reference="A Taiwan chip supplier.")
UNA = GoldItem("u", "unanswerable", "Churn?", "abstain", "ACME", 2024)


def test_grading_rules():
    judge = FakeLLM(lambda p, s: json.dumps({"correct": "Taiwan" in p.split("CANDIDATE:")[-1], "reason": "r"}))
    assert grade(NUM, "Revenue was $1.234 billion.", None, None).correct_if_answered
    assert not grade(NUM, "Revenue was $1.5 billion.", None, None).correct_if_answered
    assert not grade(UNA, "Churn was 5%.", None, None).correct_if_answered
    assert not grade(NUM, "", None, None).correct_if_answered
    assert grade(NAR, "A supplier in Taiwan.", judge, None).correct_if_answered
    assert judge.calls[0][1] == SYSTEM_JUDGE
    assert not grade(NAR, "No idea.", FakeLLM(lambda p, s: "garbage"), None).correct_if_answered
    with pytest.raises(ValueError):
        grade(NAR, "text", None, None)


def test_first_hit_rank(corpus):
    chunks = sorted(corpus["index"].chunks, key=lambda c: c.item != "7")
    assert first_hit_rank(NUM, chunks) is not None
    assert first_hit_rank(NAR, [c for c in chunks if c.item == "7"]) is None


def test_audit_faithfulness_empty():
    assert audit_faithfulness(FakeLLM(lambda p, s: "{}"), "q", "", [], None) == (0.0, 0, ())


def test_e2e_run_is_resumable_and_summarised(corpus, embedder, reranker, tmp_path):
    engine = Engine(FakeLLM(scripted), embedder, reranker, indexes={"section_ctx": corpus["index"], "fixed": corpus["index"]})
    items = [GoldItem("n1", "numeric", "What was ACME total revenue in fiscal 2024?", "answer", "ACME", 2024, 1_234e6),
             GoldItem("u1", "unanswerable", "What was ACME total revenue in fiscal 2019?", "abstain", "ACME", 2019)]
    path = tmp_path / "results.jsonl"
    run.run_e2e(engine, items, ["naive", "verified"], engine.llm, "judge", path=path)
    run.run_e2e(engine, items, ["naive", "verified"], engine.llm, "judge", path=path)  # no duplicates
    rows = run.load_results(path)
    assert len(rows) == 4
    summary = {s["config"]: s for s in run.summarize(rows)}
    assert summary["verified"]["accuracy_answerable"] == 1.0
    assert summary["verified"]["abstain_rate_unanswerable"] == 1.0
    assert summary["verified"]["faithfulness"] == 1.0
    policy, decisions, stats = run.calibrate(rows)
    assert ("verified", "n1") in decisions and "verified" in stats
    router, points = run.fit_cost_router(run.apply_decisions(rows, decisions))
    assert router.table and points


def _e2e_items():
    return [GoldItem("n1", "numeric", "What was ACME total revenue in fiscal 2024?", "answer", "ACME", 2024, 1_234e6),
            GoldItem("u1", "unanswerable", "What was ACME total revenue in fiscal 2019?", "abstain", "ACME", 2019)]


def test_e2e_concurrent_matches_sequential(corpus, embedder, reranker, tmp_path):
    indexes = {"section_ctx": corpus["index"], "fixed": corpus["index"]}
    seq, par = tmp_path / "seq.jsonl", tmp_path / "par.jsonl"
    engine = Engine(FakeLLM(scripted), embedder, reranker, indexes=indexes)
    run.run_e2e(engine, _e2e_items(), ["naive", "verified"], engine.llm, "judge", path=seq, workers=1)
    run.run_e2e(engine, _e2e_items(), ["naive", "verified"], engine.llm, "judge", path=par, workers=4)

    def key(rows):
        return sorted((r["config"], r["id"], r["answered"], r["correct_if_answered"]) for r in rows)

    assert key(run.load_results(seq)) == key(run.load_results(par))


def test_e2e_skips_transient_failures_and_stops_on_daily_quota(corpus, embedder, reranker, tmp_path):
    from diligence_rag.llm import LLMError, QuotaExhausted

    def failing(exc):
        def respond(prompt, system):
            raise exc
        return respond

    indexes = {"section_ctx": corpus["index"], "fixed": corpus["index"]}
    path = tmp_path / "results.jsonl"
    engine = Engine(FakeLLM(failing(LLMError("503"))), embedder, reranker, indexes=indexes)
    run.run_e2e(engine, _e2e_items(), ["naive"], engine.llm, "judge", path=path, workers=2)
    # The failed item is skipped, not recorded, so a re-run retries it; items that need no LLM call still finish.
    assert "n1" not in {r["id"] for r in run.load_results(path)}

    engine = Engine(FakeLLM(failing(QuotaExhausted("daily"))), embedder, reranker, indexes=indexes)
    with pytest.raises(QuotaExhausted):
        run.run_e2e(engine, _e2e_items(), ["naive"], engine.llm, "judge", path=path, workers=2)


def test_retrieval_ablation_rows(corpus, embedder, reranker):
    engine = Engine(None, embedder, reranker, indexes={"section_ctx": corpus["index"]})
    rows = run.retrieval_ablation(engine, [NUM, UNA], ("section_ctx",), k=5)
    assert len(rows) == 12 and all(r["n"] == 1 for r in rows)
    assert max(r["hit@5"] for r in rows) == 1.0


def test_build_report_with_all_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(run, "RESULTS", tmp_path / "eval" / "results.jsonl")
    ev = tmp_path / "eval"
    ev.mkdir()
    golden.save([NUM, UNA], ev / "golden.jsonl")
    (ev / "retrieval.json").write_text(json.dumps([
        {"chunking": "fixed", "mode": "dense", "rerank": False, "scope_filter": False, "n": 2, "hit@1": 0.5,
         "hit@5": 0.5, "hit@10": 1.0, "mrr@10": 0.6},
        {"chunking": "section_ctx", "mode": "hybrid", "rerank": True, "scope_filter": True, "n": 2, "hit@1": 1.0,
         "hit@5": 1.0, "hit@10": 1.0, "mrr@10": 1.0}]), encoding="utf-8")
    (ev / "temporal.json").write_text(json.dumps({"synthetic": [{"new_precision": 1.0, "new_recall": 0.5}],
                                                  "real": [{"ticker": "ACME", "from": 2023, "to": 2024}]}), encoding="utf-8")
    base = {"route_type": "numeric", "grade_method": "numeric", "grade_note": "", "shown": "", "faithfulness": None,
            "audited_claims": 0, "removed_claims": 0, "retrieval_rank": 1, "tokens_in": 100, "tokens_out": 10,
            "cost_usd": None, "latency_s": 0.1, "signals": {"top_dense": 0.8, "top_rerank": 1.0, "answerable": True,
                                                            "support_ratio": 1.0, "kept_claims": 1}}
    with (ev / "results.jsonl").open("w", encoding="utf-8") as fh:
        for cfg in ("naive", "verified"):
            for i, ok in enumerate([True, False, True]):
                fh.write(json.dumps({**base, "config": cfg, "id": f"q{i}", "qtype": "numeric", "expect": "answer",
                                     "answered": True, "correct_if_answered": ok, "candidate": "x",
                                     "confidence": 0.9 if ok else 0.4}) + "\n")
    path = build_report.build_report()
    text = path.read_text(encoding="utf-8")
    for heading in ("Golden set", "Retrieval ablation", "End-to-end results", "Temporal diff"):
        assert heading in text
    assert (tmp_path / "reports" / "pareto.png").exists() and (tmp_path / "reports" / "retrieval.png").exists()


def test_md_table_drops_all_missing_columns_and_formats_by_magnitude():
    from diligence_rag.evaluation.report import md_table

    rows = [{"config": "a", "usd": None, "lat": 16.04, "tok": 2606.0, "acc": 0.5}]
    out = md_table(rows, ["config", "usd", "lat", "tok", "acc"])
    assert "usd" not in out
    assert "| a | 16.0 | 2,606 | 0.500 |" in out


def test_paired_bootstrap_brackets_point_estimates_and_flags_clear_gaps():
    from diligence_rag.evaluation.stats import ci_table, paired_bootstrap

    def row(cfg, i, ok):
        return {"config": cfg, "id": f"q{i}", "expect": "answer", "answered": True, "correct_if_answered": ok,
                "faithfulness": 1.0, "cost_usd": None, "tokens_in": 1, "tokens_out": 1, "latency_s": 1.0}

    rows = [row("naive", i, i % 2 == 0) for i in range(40)] + [row("hybrid_rerank", i, True) for i in range(40)]
    boot = {b["config"]: b for b in paired_bootstrap(rows, "hybrid_rerank", n_boot=200)}
    lo, hi = boot["naive"]["utility_per_q_ci"]
    assert lo <= boot["naive"]["utility_per_q"] <= hi
    assert boot["hybrid_rerank"]["utility_per_q_diff_ci"] == (0.0, 0.0)
    assert boot["naive"]["utility_per_q_diff_ci"][1] < 0  # half wrong at -3 is clearly worse
    table = ci_table(list(boot.values()), "hybrid_rerank")
    assert "| naive |" in table and "*" in table and "reference" in table
