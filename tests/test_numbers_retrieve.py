import numpy as np
import pytest

from diligence_rag import numbers
from diligence_rag.index import Index, tokenize
from diligence_rag.retrieve import Retriever, Scope, parse_scope, rrf


def test_extract_scales_and_skips_years():
    vals = numbers.extract("In 2024 revenue was $391.0 billion, up 2%, versus 1,234 units and $5 million.")
    assert numbers.Value(391.0e9, False, True) in vals
    assert numbers.Value(2.0, True, True) in vals
    assert numbers.Value(1234.0, False, False) in vals
    assert numbers.Value(5e6, False, True) in vals
    assert all(v.amount != 2024 for v in vals)


def test_matches_implicit_table_scale():
    claim = numbers.extract("$391.0 billion")[0]
    table = numbers.extract("Net sales | 391,035")[0]
    assert numbers.matches(claim, table)
    assert not numbers.matches(numbers.extract("$350 billion")[0], table)


def test_percent_only_matches_percent():
    assert not numbers.matches(numbers.Value(5, True, True), numbers.Value(5, False, False))


def test_ungrounded_flags_invented_figures():
    src = "Total net revenue was $1,234 million in fiscal 2024."
    assert numbers.ungrounded("Revenue was $1.234 billion in 2024.", src) == []
    assert numbers.ungrounded("Revenue was $1.5 billion.", src)
    assert numbers.ungrounded("It has 3 segments.", src) == []  # small counts ignored


def test_parse_scope_aliases_years_and_tickers():
    known = {"AAPL", "JPM", "KO", "ACME"}
    s = parse_scope("How did Apple and Coca-Cola do in fiscal 2024 vs FY23?", known)
    assert s.tickers == ("AAPL", "KO") and s.years == (2023, 2024)
    assert parse_scope("ACME risk factors", known).tickers == ("ACME",)
    assert parse_scope("acme risk factors", known).tickers == ()  # tickers are case-sensitive
    assert parse_scope("the purchase price", known).tickers == ()  # 'chase' alias must not fire


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert fused[1] == fused[2] > fused[3] > 0


def test_scope_admits():
    s = Scope(("ACME",), (2024,))
    from diligence_rag.chunk import Chunk

    assert s.admits(Chunk("x", "ACME", "A", 2024, "1A", "t"))
    assert not s.admits(Chunk("x", "ACME", "A", 2023, "1A", "t"))


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_respects_scope(corpus, embedder, mode):
    r = Retriever(corpus["index"], embedder).search("ACME supplier in Taiwan 2023", k=3, mode=mode)
    assert r.hits and all(h.chunk.ticker == "ACME" and h.chunk.fiscal_year == 2023 for h in r.hits)
    assert "Taiwan" in r.hits[0].chunk.text


def test_search_rerank_and_empty_scope(corpus, embedder, reranker):
    retr = Retriever(corpus["index"], embedder, reranker)
    r = retr.search("Bolt new plant in Mexico", k=2, rerank=True, scope=Scope(("BOLT",)))
    assert r.hits[0].rerank_score is not None and "Mexico" in r.hits[0].chunk.text
    assert retr.search("ACME revenue 2019").hits == []
    with pytest.raises(ValueError):
        retr.search("x", mode="sparse")


def test_index_roundtrip(tmp_path, corpus):
    idx = corpus["index"]
    idx.save(tmp_path / "ix")
    loaded = Index.load(tmp_path / "ix")
    assert [c.id for c in loaded.chunks] == [c.id for c in idx.chunks]
    assert np.allclose(loaded.vectors, idx.vectors)
    assert loaded.years("ACME") == [2023, 2024] and set(loaded.companies()) == {"ACME", "BOLT"}
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path / "missing")
    with pytest.raises(ValueError):
        Index(idx.chunks, idx.vectors[:1])


def test_tokenize_drops_stopwords():
    assert tokenize("The revenue of $1.5 billion") == ["revenue", "1.5", "billion"]
