"""Golden question set, built so that most ground truth is NOT produced by an LLM.

- numeric: truth comes from the company's own XBRL facts for that exact filing (SEC API)
- unanswerable: out-of-corpus years/companies, and details verified absent from the filing
- narrative: LLM-proposed question + verbatim evidence quote, kept only if the quote is
  found in the source chunk (deterministic check); answers graded by an LLM judge
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from .. import config, numbers
from ..chunk import Chunk
from ..edgar import Filing, load_local_filings
from ..index import Index
from ..llm import LLM, LLMError, QuotaExhausted, parse_json
from ..verify import norm

REVENUE_TAGS = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
)
NET_INCOME_TAGS = ("NetIncomeLoss", "ProfitLoss")
OUT_OF_CORPUS_COMPANIES = ("Netflix", "Meta Platforms", "Intel", "Starbucks", "Costco", "Oracle")
ABSENT_DETAILS = (
    ("What was {poss} customer churn rate in fiscal year {fy}?", ("churn",)),
    ("How many franchise locations did {name} operate at the end of fiscal year {fy}?", ("franchise",)),
    ("What was {poss} employee turnover rate in fiscal year {fy}?", ("turnover",)),
    ("What did {name} report as its net promoter score for fiscal year {fy}?", ("promoter",)),
)
# False-premise questions: a business line the company plausibly could have but does not report in that
# filing (exited, spun off, rumoured or a peer's line). Retrieval still finds revenue passages, so the
# model is tempted to answer with a nearby figure. Each line is verified absent before it is used.
FALSE_PREMISES = {
    "AAPL": ("electric vehicle", ("electric vehicle",)), "MSFT": ("smartphone", ("smartphone", "windows phone")),
    "NVDA": ("smartphone chip", ("smartphone",)), "AMZN": ("car rental", ("car rental",)),
    "TSLA": ("electric aircraft", ("aircraft",)), "JPM": ("cryptocurrency exchange", ("cryptocurrency exchange",)),
    "PFE": ("animal health", ("animal health",)), "XOM": ("solar panel", ("solar",)),
    "WMT": ("cruise line", ("cruise",)), "KO": ("snack food", ("snack",)), "NKE": ("golf equipment", ("golf",)),
    "DIS": ("video game publishing", ("video game publish",)), "BA": ("private jet charter", ("charter",)),
    "CAT": ("farm equipment", ("farm equipment", "agricultural equipment")),
    "JNJ": ("animal health", ("animal health",)),
}
PREMISE_TEMPLATE = "How much revenue did {name} generate from its {line} business in fiscal year {fy}?"
NUMERIC_TEMPLATES = {
    "revenue": "What was {poss} total revenue for fiscal year {fy}?",
    "net_income": "How much net income did {name} report for fiscal year {fy}?",
}
SHORT_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon", "TSLA": "Tesla",
    "JPM": "JPMorgan Chase", "JNJ": "Johnson & Johnson", "PFE": "Pfizer", "XOM": "Exxon Mobil",
    "WMT": "Walmart", "KO": "Coca-Cola", "NKE": "Nike", "DIS": "Disney", "BA": "Boeing", "CAT": "Caterpillar",
}


def possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


@dataclass(frozen=True)
class GoldItem:
    id: str
    qtype: str  # numeric | narrative | unanswerable
    question: str
    expect: str  # answer | abstain
    ticker: str = ""
    year: int = 0
    truth_value: float | None = None
    evidence_quote: str = ""
    reference: str = ""
    origin: str = ""  # xbrl | template | llm
    meta: dict = field(default_factory=dict)


def _days(a: str, b: str) -> int:
    return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)


def xbrl_value(facts: dict, filing: Filing, tags: tuple[str, ...]) -> float | None:
    """Annual USD value reported in this exact filing for the period ending at its report date."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        for row in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if row.get("accn") != filing.accession or "start" not in row:
                continue
            if _days(row["end"], filing.report_date) <= 7 and 350 <= _days(row["start"], row["end"]) <= 380:
                return float(row["val"])
    return None


def chunk_has_value(chunk: Chunk, value: float) -> bool:
    target = numbers.Value(value, False, True)
    return any(numbers.matches(target, v, rel=0.01) for v in numbers.extract(chunk.text))


def numeric_items(index: Index, filings: list[Filing]) -> list[GoldItem]:
    items = []
    for f in filings:
        path = config.FACTS_DIR / f"{f.ticker}.json"
        if not path.exists():
            continue
        facts = json.loads(path.read_text(encoding="utf-8"))
        chunks = [c for c in index.chunks if c.ticker == f.ticker and c.fiscal_year == f.fiscal_year]
        for metric, tags in (("revenue", REVENUE_TAGS), ("net_income", NET_INCOME_TAGS)):
            value = xbrl_value(facts, f, tags)
            if value is None:
                continue
            # Only keep facts that are actually stated in the indexed narrative sections.
            if not any(chunk_has_value(c, value) for c in chunks):
                continue
            name = SHORT_NAMES.get(f.ticker, f.company)
            q = NUMERIC_TEMPLATES[metric].format(name=name, poss=possessive(name), fy=f.fiscal_year)
            items.append(GoldItem(f"num-{f.ticker}-{f.fiscal_year}-{metric}", "numeric", q, "answer",
                                  f.ticker, f.fiscal_year, value, origin="xbrl", meta={"metric": metric}))
    return items


def unanswerable_items(index: Index, rng: random.Random, n_absent: int = 8) -> list[GoldItem]:
    items = []
    tickers = sorted(index.companies())
    for t in rng.sample(tickers, min(4, len(tickers))):
        fy = index.years(t)[0] - 4
        q = NUMERIC_TEMPLATES["revenue"].format(poss=possessive(SHORT_NAMES.get(t, t)), fy=fy)
        items.append(GoldItem(f"una-year-{t}-{fy}", "unanswerable", q, "abstain", t, fy, origin="template",
                              meta={"kind": "year_out_of_corpus"}))
    for name in OUT_OF_CORPUS_COMPANIES:
        q = f"What were {possessive(name)} most significant risk factors in its latest 10-K?"
        items.append(GoldItem(f"una-co-{name.split()[0].lower()}", "unanswerable", q, "abstain",
                              origin="template", meta={"kind": "company_out_of_corpus"}))
    candidates = [(t, fy, tpl, kws) for t in tickers for fy in index.years(t) for tpl, kws in ABSENT_DETAILS]
    rng.shuffle(candidates)
    for t, fy, tpl, kws in candidates:
        if sum(i.meta.get("kind") == "absent_detail" for i in items) >= n_absent:
            break
        texts = [c.text.lower() for c in index.chunks if c.ticker == t and c.fiscal_year == fy]
        if any(k in txt for k in kws for txt in texts):
            continue  # detail is present: not a valid unanswerable question
        name = SHORT_NAMES.get(t, t)
        q = tpl.format(name=name, poss=possessive(name), fy=fy)
        items.append(GoldItem(f"una-absent-{t}-{fy}-{kws[0]}", "unanswerable", q, "abstain", t, fy,
                              origin="template", meta={"kind": "absent_detail", "keywords": list(kws)}))
    return items


def false_premise_items(index: Index, rng: random.Random,
                        premises: dict[str, tuple[str, tuple[str, ...]]] = FALSE_PREMISES) -> list[GoldItem]:
    """Near-miss unanswerables: one per company, kept only if the line is absent from that filing."""
    items: list[GoldItem] = []
    for t in sorted(index.companies()):
        if t not in premises or not index.years(t):
            continue
        line, kws = premises[t]
        fy = rng.choice(index.years(t))
        text = " ".join(c.text.lower() for c in index.chunks if c.ticker == t and c.fiscal_year == fy)
        if any(k in text for k in kws):
            continue  # the company does report it: not a false premise
        q = PREMISE_TEMPLATE.format(name=SHORT_NAMES.get(t, t), line=line, fy=fy)
        items.append(GoldItem(f"una-premise-{t}-{fy}", "unanswerable", q, "abstain", t, fy, origin="template",
                              meta={"kind": "false_premise", "keywords": list(kws)}))
    return items


SYSTEM_QGEN = """You write evaluation questions for a due-diligence assistant over SEC 10-K filings.
Given one passage, write ONE specific question that this passage alone fully answers.
The question must name the company and the fiscal year, must not mention "the passage",
and should be what an investor or consultant would really ask (risks, strategy, segments, drivers).
Return JSON only: {"question": "...", "reference_answer": "one or two sentences",
"evidence_quote": "a VERBATIM span of 8-40 words copied from the passage that supports the answer"}"""


def narrative_items(llm: LLM, index: Index, rng: random.Random, n: int, model: str | None = None,
                    workers: int = 4) -> list[GoldItem]:
    pool = [c for c in index.chunks if c.item in ("1", "1A", "7") and len(c.text.split()) > 120]
    rng.shuffle(pool)
    # Pick candidates up front (spread across companies), with spares for rejected generations.
    cap, per_company, candidates = max(2, n // 10), {}, []
    for c in pool:
        if len(candidates) >= int(n * 1.5) + 5:
            break
        if per_company.get(c.ticker, 0) < cap:
            candidates.append(c)
            per_company[c.ticker] = per_company.get(c.ticker, 0) + 1
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        proposals = list(ex.map(lambda c: _propose(llm, c, model), candidates))
    items = [p for p in proposals if p is not None]
    return items[:n]


def _propose(llm: LLM, c, model: str | None) -> GoldItem | None:
    name = SHORT_NAMES.get(c.ticker, c.company)
    prompt = f"Company: {name} ({c.ticker}). Filing: 10-K fiscal year {c.fiscal_year}, Item {c.item}.\n\nPASSAGE:\n{c.text}"
    try:
        data = parse_json(llm.complete(prompt, system=SYSTEM_QGEN, model=model).text)
    except QuotaExhausted:
        raise
    except LLMError:
        return None
    quote = str(data.get("evidence_quote", ""))
    if len(norm(quote)) < 30 or norm(quote) not in norm(c.text) or not data.get("question"):
        return None  # reject questions whose evidence the generator invented
    return GoldItem(f"nar-{c.id}", "narrative", str(data["question"]), "answer", c.ticker, c.fiscal_year,
                    evidence_quote=quote, reference=str(data.get("reference_answer", "")), origin="llm",
                    meta={"chunk": c.id, "item": c.item})


def build(index: Index, llm: LLM | None, n_narrative: int = 30, seed: int = 7) -> list[GoldItem]:
    rng = random.Random(seed)
    filings = [f for f, _ in load_local_filings()]
    items = numeric_items(index, filings) + unanswerable_items(index, rng)
    if llm is not None and n_narrative:
        items += narrative_items(llm, index, rng, n_narrative)
    # own RNG, appended last: adding this family left every earlier item unchanged
    return items + false_premise_items(index, random.Random(seed + 1))


def save(items: list[GoldItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(asdict(it)) + "\n")


def load(path: Path) -> list[GoldItem]:
    if not path.exists():
        raise FileNotFoundError(f"No golden set at {path}. Run: python -m diligence_rag golden")
    with path.open(encoding="utf-8") as fh:
        return [GoldItem(**json.loads(line)) for line in fh if line.strip()]
