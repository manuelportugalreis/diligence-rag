import json
import random

from conftest import BASE_RISKS

from diligence_rag.evaluation.temporal_eval import perturb, real_changes, synthetic
from diligence_rag.generate import SYSTEM_ANSWER
from diligence_rag.llm import FakeLLM
from diligence_rag.pipeline import PRESETS, Engine
from diligence_rag.temporal import SYSTEM_DIFF, added_words, align, diff_section, is_temporal
from diligence_rag.verify import SYSTEM_VERIFY


def test_align_classifies_changes(embedder):
    a = BASE_RISKS[:3]
    b = [BASE_RISKS[0], BASE_RISKS[1] + " We were fined by a regulator in Ireland during the year.", BASE_RISKS[3]]
    d = align(a, b, embedder)
    assert d.unchanged == 1
    assert [m.after for m in d.modified] == [b[1]]
    assert "fined by a regulator in Ireland" in d.modified[0].added_text
    assert d.new == [BASE_RISKS[3]] and d.removed == [BASE_RISKS[2]]


def test_align_empty_side(embedder):
    d = align([], ["x" * 50], embedder)
    assert d.new == ["x" * 50] and d.removed == []


def test_added_words_ignores_tiny_edits():
    assert added_words("a b c d", "a b c d e") == ""
    assert added_words("a b", "a new clause here b") == "new clause here"


def test_is_temporal():
    assert is_temporal("Compare risks", (2023, 2024))
    assert is_temporal("What new risks were added?", ())
    assert not is_temporal("What was revenue?", (2024,))


def test_diff_section_reads_filings_from_disk(corpus, embedder):
    d = diff_section("ACME", 2023, 2024, embedder)
    assert d.ticker == "ACME" and (d.year_a, d.year_b) == (2023, 2024)
    assert any("Generative AI" in p for p in d.new)
    assert any("foreign currency" in p for p in d.removed)
    assert diff_section("ACME", 2019, 2024, embedder).removed == []


def test_perturb_and_synthetic_eval(corpus, embedder):
    rng = random.Random(1)
    paras = [f"Paragraph {i} sentence one is long enough. Sentence two explains the risk in detail." for i in range(20)]
    donor = [f"Donor risk {i} covers a completely different topic about shipping lanes and port congestion "
             f"affecting deliveries." for i in range(6)]
    e = perturb(paras, donor, rng)
    assert len(e.removed) == 3 and len(e.added) == 3 and e.modified
    assert not (e.removed & set(e.after))
    assert synthetic(embedder, [("ACME", 2024), ("BOLT", 2024)]) == []  # sections too short: skipped
    rows = real_changes(embedder, [("ACME", 2023, 2024)])
    assert rows[0]["new"] >= 1 and rows[0]["removed"] >= 1


def scripted(prompt: str, system: str) -> str:
    if system == SYSTEM_ANSWER:
        if "fiscal 2019" in prompt or "Zeta" in prompt:
            return json.dumps({"answerable": False, "answer": ""})
        return json.dumps({"answerable": True, "answer": "Acme revenue was $1,234 million in fiscal 2024 [S1]."})
    if system == SYSTEM_VERIFY:
        if "generative AI competition risk" in prompt.split("ANSWER TO AUDIT:")[-1]:
            return json.dumps({"claims": [{"claim": "Acme added a risk about generative AI competition.",
                                           "sources": [2], "verdict": "supported",
                                           "quote": "Generative AI features in competitor products"}]})
        return json.dumps({"claims": [{"claim": "Acme revenue was $1,234 million in fiscal 2024.", "sources": [1],
                                       "verdict": "supported", "quote": "Total net revenue was $1,234 million"}]})
    if system == SYSTEM_DIFF:
        return json.dumps({"answerable": True, "answer": "Acme added a generative AI competition risk [N2]."})
    raise AssertionError(system)


def _engine(corpus, embedder, reranker):
    return Engine(FakeLLM(scripted), embedder, reranker, indexes={"section_ctx": corpus["index"], "fixed": corpus["index"]})


def test_engine_answers_with_verified_claims(corpus, embedder, reranker):
    ans = _engine(corpus, embedder, reranker).ask("What was ACME total revenue in fiscal 2024?", PRESETS["verified"])
    assert ans.route == "qa" and ans.answered
    assert ans.text == "Acme revenue was $1,234 million in fiscal 2024. [S1]"
    assert ans.candidate == ans.text and ans.confidence == 1.0
    assert ans.tokens[0] > 0 and ans.latency_s >= 0 and ans.cost_usd is None


def test_engine_abstains_when_no_evidence(corpus, embedder, reranker):
    engine = _engine(corpus, embedder, reranker)
    ans = engine.ask("What was ACME total revenue in fiscal 2019?", PRESETS["verified"])
    assert not ans.answered and ans.text == "" and ans.sources == []
    naive = engine.ask("What was Zeta revenue?", PRESETS["naive"])
    assert not naive.answered


def test_engine_unverified_config_shows_draft(corpus, embedder, reranker):
    ans = _engine(corpus, embedder, reranker).ask("What was ACME revenue in 2024?", PRESETS["hybrid"])
    assert ans.answered and ans.claims == [] and "[S1]" in ans.text


def test_engine_temporal_route(corpus, embedder, reranker):
    ans = _engine(corpus, embedder, reranker).ask("What new risks did ACME add?", PRESETS["verified"])
    assert ans.route == "temporal" and ans.answered
    assert "generative AI" in ans.text


def test_engine_temporal_needs_two_years(corpus, embedder, reranker):
    ans = _engine(corpus, embedder, reranker).ask("What new risks did BOLT add?", PRESETS["verified"])
    assert ans.route == "temporal" and not ans.answered


def test_latency_counts_api_time_not_queueing_or_cache_replays(corpus, embedder, reranker):
    import time
    from dataclasses import replace

    class SlowQueueLLM(FakeLLM):
        """Each call waits 0.3s in a client-side queue, but the API itself reported 2.0s."""

        def complete(self, prompt, **kw):
            time.sleep(0.3)
            return replace(super().complete(prompt, **kw), latency_s=2.0)

    eng = Engine(SlowQueueLLM(scripted), embedder, reranker, indexes={"section_ctx": corpus["index"]})
    ans = eng.ask("What was ACME total revenue in fiscal 2024?", PRESETS["verified"])
    n = len(ans.calls)
    assert n == 2
    assert 2.0 * n <= ans.latency_s < 2.0 * n + 0.25  # queueing (0.6s) excluded, API time included
