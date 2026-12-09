"""Scope-aware hybrid retrieval: entity/year filters, BM25 + dense fused by RRF, optional reranking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .chunk import Chunk
from .embed import Embedder, Reranker
from .index import Index, tokenize

RRF_K = 60
MODES = ("bm25", "dense", "hybrid")

# Names people actually use; SEC titles ("COCA COLA CO", "Walt Disney Co") are not enough.
ALIASES = {
    "AAPL": ("apple",), "MSFT": ("microsoft",), "NVDA": ("nvidia",), "AMZN": ("amazon",),
    "TSLA": ("tesla",), "JPM": ("jpmorgan", "jp morgan", "j.p. morgan", "chase"),
    "JNJ": ("johnson & johnson", "johnson and johnson", "j&j"), "PFE": ("pfizer",),
    "XOM": ("exxon", "exxonmobil", "exxon mobil"), "WMT": ("walmart", "wal-mart"),
    "KO": ("coca-cola", "coca cola", "coke"), "NKE": ("nike",), "DIS": ("disney",),
    "BA": ("boeing",), "CAT": ("caterpillar",),
}


@dataclass(frozen=True)
class Scope:
    tickers: tuple[str, ...] = ()
    years: tuple[int, ...] = ()

    def admits(self, c: Chunk) -> bool:
        return (not self.tickers or c.ticker in self.tickers) and (not self.years or c.fiscal_year in self.years)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_sim: float
    rerank_score: float | None = None


@dataclass(frozen=True)
class Retrieval:
    query: str
    scope: Scope
    hits: list[Hit] = field(default_factory=list)


def parse_scope(query: str, known_tickers: set[str]) -> Scope:
    q = query.lower()
    tickers = []
    for t in sorted(known_tickers):
        names = ALIASES.get(t, ())
        if re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", query) and len(t) > 1:
            tickers.append(t)
        elif any(re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", q) for n in names):
            tickers.append(t)
    years = {int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", q)}
    years |= {2000 + int(y) for y in re.findall(r"\bfy\s?'?(\d{2})\b", q)}
    return Scope(tuple(tickers), tuple(sorted(years)))


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, reranker: Reranker | None = None):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.tickers = set(index.companies())

    def search(
        self, query: str, k: int = 8, mode: str = "hybrid", rerank: bool = False,
        use_scope: bool = True, scope: Scope | None = None, candidates: int = 40,
    ) -> Retrieval:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        scope = scope or (parse_scope(query, self.tickers) if use_scope else Scope())
        allowed = np.array([scope.admits(c) for c in self.index.chunks], dtype=bool)
        if not allowed.any():
            return Retrieval(query, scope, [])
        dense = self.index.vectors @ self.embedder.embed_query(query)
        rankings = []
        if mode in ("dense", "hybrid"):
            rankings.append(_top(np.where(allowed, dense, -np.inf), candidates, allowed))
        if mode in ("bm25", "hybrid"):
            lexical = np.asarray(self.index.bm25.get_scores(tokenize(query)))
            rankings.append(_top(np.where(allowed, lexical, -np.inf), candidates, allowed))
        fused = rrf(rankings)
        order = sorted(fused, key=fused.get, reverse=True)[:candidates]
        hits = [Hit(self.index.chunks[i], fused[i], float(dense[i])) for i in order]
        if rerank and self.reranker and hits:
            scores = self.reranker.score(query, [h.chunk.index_text for h in hits])
            hits = [Hit(h.chunk, s, h.dense_sim, s) for h, s in zip(hits, scores)]
            hits.sort(key=lambda h: h.score, reverse=True)
        return Retrieval(query, scope, hits[:k])


def _top(scores: np.ndarray, n: int, allowed: np.ndarray) -> list[int]:
    n = min(n, int(allowed.sum()))
    idx = np.argpartition(-scores, n - 1)[:n]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]
