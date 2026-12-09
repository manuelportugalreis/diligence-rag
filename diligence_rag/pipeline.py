"""End-to-end pipelines. A PipelineConfig is one point in the cost/quality space the router chooses from."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from . import config
from .abstain import Policy, Signals
from .embed import Embedder, Reranker
from .generate import draft_answer
from .index import Index, index_dir
from .llm import LLM, LLMResult
from .retrieve import Retriever, parse_scope
from .temporal import diff_section, is_temporal, summarise_diff
from .verify import Claim, verify


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    chunking: str = "section_ctx"
    mode: str = "hybrid"
    rerank: bool = True
    k: int = 6
    model: str = "small"  # "small" | "large"
    verify: bool = True

    def model_id(self) -> str:
        return config.model_small() if self.model == "small" else config.model_large()


PRESETS = {
    c.name: c for c in (
        PipelineConfig("naive", chunking="fixed", mode="dense", rerank=False, k=5, verify=False),
        PipelineConfig("hybrid", rerank=False, verify=False),
        PipelineConfig("hybrid_rerank", verify=False),
        PipelineConfig("verified", verify=True),
        PipelineConfig("verified_large", model="large", verify=True),
    )
}


@dataclass(frozen=True)
class Answer:
    question: str
    config: str
    route: str  # "qa" | "temporal"
    text: str
    answered: bool
    draft: str
    claims: list[Claim]
    sources: list[str]  # chunk ids, in [S#] order
    signals: Signals
    confidence: float
    calls: list[LLMResult] = field(default_factory=list)
    latency_s: float = 0.0
    candidate: str = ""  # what would be shown if the abstention gate let it through

    @property
    def tokens(self) -> tuple[int, int]:
        return sum(c.input_tokens for c in self.calls), sum(c.output_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float | None:
        costs = [c.cost_usd() for c in self.calls]
        return None if any(c is None for c in costs) else sum(costs)


class Engine:
    def __init__(self, llm: LLM, embedder: Embedder, reranker: Reranker | None = None,
                 policy: Policy | None = None, indexes: dict[str, Index] | None = None):
        self.llm = llm
        self.embedder = embedder
        self.reranker = reranker
        self.policy = policy or Policy()
        self._indexes = dict(indexes or {})
        self._retrievers: dict[str, Retriever] = {}

    def retriever(self, chunking: str) -> Retriever:
        if chunking not in self._retrievers:
            index = self._indexes.get(chunking) or Index.load(index_dir(chunking))
            self._retrievers[chunking] = Retriever(index, self.embedder, self.reranker)
        return self._retrievers[chunking]

    def ask(self, question: str, cfg: PipelineConfig) -> Answer:
        t0 = time.perf_counter()
        retr = self.retriever(cfg.chunking)
        scope = parse_scope(question, retr.tickers)
        timer = _CallTimer(self.llm)
        if len(scope.tickers) == 1 and is_temporal(question, scope.years):
            ans = self._temporal(question, cfg, retr, scope, timer)
        else:
            ans = self._qa(question, cfg, retr, scope, timer)
        local = time.perf_counter() - t0 - timer.wall
        return _with_latency(ans, local + sum(c.latency_s for c in ans.calls))

    def _qa(self, question, cfg, retr, scope, llm: LLM) -> Answer:
        found = retr.search(question, k=cfg.k, mode=cfg.mode, rerank=cfg.rerank, scope=scope)
        hits = found.hits
        draft = draft_answer(llm, question, hits, model=cfg.model_id())
        calls = list(draft.calls)
        claims: list[Claim] = []
        if cfg.verify and draft.answerable:
            ver = verify(llm, draft, model=cfg.model_id())
            claims, calls = ver.claims, calls + ver.calls
            text, ratio, kept = ver.final_text, ver.support_ratio, sum(c.kept for c in claims)
        else:
            text, ratio, kept = draft.text, float(draft.answerable), int(draft.answerable)
        signals = Signals(
            top_dense=max((h.dense_sim for h in hits), default=0.0),
            top_rerank=max((h.rerank_score or 0.0 for h in hits), default=0.0),
            answerable=draft.answerable, support_ratio=ratio, kept_claims=kept,
        )
        conf = self.policy.confidence(signals) if cfg.verify else float(draft.answerable)
        answered = (self.policy.should_answer(signals) if cfg.verify else draft.answerable) and bool(text)
        return Answer(question, cfg.name, "qa", text if answered else "", answered, draft.text, claims,
                      [h.chunk.id for h in hits], signals, conf, calls, candidate=text)

    def _temporal(self, question, cfg, retr, scope, llm: LLM) -> Answer:
        ticker = scope.tickers[0]
        years = sorted(scope.years)[-2:] if len(scope.years) >= 2 else retr.index.years(ticker)[-2:]
        if len(years) < 2:
            return _refusal(question, cfg.name, "temporal")
        diff = diff_section(ticker, years[0], years[1], self.embedder)
        res = summarise_diff(llm, question, diff, model=cfg.model_id())
        ver = res.verification
        kept = sum(c.kept for c in ver.claims)
        signals = Signals(1.0, 0.0, res.draft.answerable, ver.support_ratio, kept)
        answered = kept > 0
        return Answer(question, cfg.name, "temporal", ver.final_text if answered else "", answered,
                      res.draft.text, ver.claims, [h.chunk.id for h in res.draft.sources], signals,
                      ver.support_ratio, res.calls, candidate=ver.final_text)


class _CallTimer:
    """Wraps the LLM for one question and records the wall time spent inside it.

    Reported latency = local work (retrieval, rerank, diff) + each model call's own API time as measured
    when it was made. That excludes client-side rate-limit queueing and retries, and stays meaningful when
    the evaluation is replayed from the cache.
    """

    def __init__(self, llm: LLM):
        self._llm = llm
        self.wall = 0.0

    def complete(self, prompt: str, **kwargs) -> LLMResult:
        t0 = time.perf_counter()
        try:
            return self._llm.complete(prompt, **kwargs)
        finally:
            self.wall += time.perf_counter() - t0


def _refusal(question: str, cfg_name: str, route: str) -> Answer:
    return Answer(question, cfg_name, route, "", False, "", [], [], Signals(0, 0, False, 0, 0), 0.0)


def _with_latency(a: Answer, seconds: float) -> Answer:
    return replace(a, latency_s=seconds)
