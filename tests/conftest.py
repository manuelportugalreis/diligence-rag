from __future__ import annotations

import json

import pytest

from diligence_rag import config
from diligence_rag.chunk import DocMeta, chunk_filing
from diligence_rag.embed import HashEmbedder, OverlapReranker
from diligence_rag.index import Index
from diligence_rag.parse import extract_sections

BASE_RISKS = [
    "We depend on a single supplier in Taiwan for the advanced chips used in our widgets, and any disruption "
    "to that supplier could halt production for several quarters and materially reduce our revenue.",
    "Our business is subject to extensive data privacy regulation in the European Union, and new rules could "
    "require costly changes to how we collect and process customer information across our platforms.",
    "Fluctuations in foreign currency exchange rates, especially the euro and the yen, affect our reported "
    "revenue and margins because a majority of our sales occur outside the United States.",
    "We face intense competition from larger companies with greater resources, which could force us to lower "
    "prices, increase marketing spend, and accept lower gross margins on our core widget products.",
]


def make_10k(company: str, year: int, risks: list[str], revenue_millions: str, extra_mdna: str = "") -> str:
    toc = "".join(
        f"<tr><td>Item {i}.</td><td>{t}</td><td>{p}</td></tr>"
        for i, t, p in (("1", "Business", 3), ("1A", "Risk Factors", 9), ("7", "MD&amp;A", 30), ("8", "Financials", 50))
    )
    risk_html = "".join(f"<p><b>Risk heading {n}</b></p><p>{r}</p>" for n, r in enumerate(risks, 1))
    return f"""<html><head><title>10-K</title></head><body>
<div style="display:none"><p>HIDDEN XBRL HEADER 999999</p></div>
<p>TABLE OF CONTENTS</p><table>{toc}</table>
<p><b>Item 1. Business</b></p>
<p>{company} designs, manufactures and sells industrial widgets and related software subscriptions to
manufacturers in North America, Europe and Asia. The company operates two segments: Widgets and Software.</p>
<p><b>Item 1A. Risk Factors</b></p>{risk_html}
<p><b>Item 7. Management&#8217;s Discussion and Analysis</b></p>
<p>Total net revenue was ${revenue_millions} million in fiscal {year}, driven by higher widget volumes in
Europe and growth in software subscriptions. {extra_mdna}</p>
<table><tr><td>Net revenue</td><td>$</td><td>{revenue_millions}</td></tr></table>
<p><b>Item 8. Financial Statements</b></p><p>Audited statements follow in this section of the report.</p>
</body></html>"""


@pytest.fixture
def html_2024() -> str:
    return make_10k("Acme Corp", 2024, BASE_RISKS, "1,234")


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Two companies x two years on disk (raw dir patched) + a section_ctx index."""
    raw = tmp_path / "raw"
    monkeypatch.setattr(config, "RAW_DIR", raw)
    docs = {
        ("ACME", 2023): make_10k("Acme Corp", 2023, BASE_RISKS[:3], "1,100"),
        ("ACME", 2024): make_10k(
            "Acme Corp", 2024,
            [BASE_RISKS[0], BASE_RISKS[1] + " We were fined by a regulator in Ireland during the year.",
             BASE_RISKS[3],
             "Generative AI features in competitor products could reduce demand for our software subscriptions "
             "and require significant new investment in our own machine learning capabilities."],
            "1,234"),
        ("BOLT", 2024): make_10k("Bolt Inc", 2024, BASE_RISKS[2:], "560", "Bolt opened a new plant in Mexico."),
    }
    chunks = []
    for (ticker, year), html in docs.items():
        d = raw / ticker
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{year}.htm").write_text(html, encoding="utf-8")
        meta = {"ticker": ticker, "company": "Acme Corp" if ticker == "ACME" else "Bolt Inc", "cik": 1,
                "accession": f"0000-{year}", "form": "10-K", "report_date": f"{year}-12-31",
                "filing_date": f"{year + 1}-02-15", "primary_doc": "x.htm"}
        (d / f"{year}.json").write_text(json.dumps(meta), encoding="utf-8")
        sections = extract_sections(html, config.SECTIONS_KEPT)
        chunks += chunk_filing(DocMeta(ticker, meta["company"], year), sections, "section_ctx")
    from diligence_rag import temporal

    temporal.section_paragraphs.cache_clear()
    index = Index.build(chunks, HashEmbedder())
    return {"raw": raw, "index": index, "docs": docs}


@pytest.fixture
def reranker() -> OverlapReranker:
    return OverlapReranker()
