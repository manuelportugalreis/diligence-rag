"""Download 10-K filings and XBRL company facts from SEC EDGAR (public, free).

Respects the SEC fair-access policy: identified User-Agent and <= 10 requests/s.
Everything is cached on disk, so a second run makes no network calls.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from . import config

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


@dataclass(frozen=True)
class Filing:
    ticker: str
    company: str
    cik: int
    accession: str
    form: str
    report_date: str  # fiscal period end, YYYY-MM-DD
    filing_date: str
    primary_doc: str

    @property
    def fiscal_year(self) -> int:
        """Year of the fiscal period end (e.g. Apple FY ending Sep-2024 -> 2024)."""
        return int(self.report_date[:4])

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, acc=self.accession.replace("-", ""), doc=self.primary_doc
        )


class SecClient:
    def __init__(self, user_agent: str | None = None, session: requests.Session | None = None):
        self._session = session or requests.Session()
        self._session.headers.update(
            {"User-Agent": user_agent or config.sec_user_agent(), "Accept-Encoding": "gzip, deflate"}
        )
        self._last = 0.0

    def get(self, url: str) -> requests.Response:
        wait = config.SEC_MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            self._last = time.monotonic()
            resp = self._session.get(url, timeout=60)
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp
        raise RuntimeError(f"SEC kept rate-limiting {url}")


def ticker_map(client: SecClient) -> dict[str, tuple[int, str]]:
    """ticker -> (cik, company name), from SEC's official mapping."""
    data = client.get(TICKERS_URL).json()
    return {row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()}


def _ten_ks(columns: dict, ticker: str, company: str, cik: int) -> list[Filing]:
    rows = zip(
        columns["form"], columns["accessionNumber"], columns["reportDate"],
        columns["filingDate"], columns["primaryDocument"],
    )
    return [
        Filing(ticker, company, cik, acc, form, rep, fil, doc)
        for form, acc, rep, fil, doc in rows
        if form == "10-K" and rep and doc
    ]


def select_10k(submissions: dict, ticker: str, company: str, cik: int, n: int, older_pages: list[dict] | None = None) -> list[Filing]:
    """Most recent n original 10-K filings (amendments excluded).

    `older_pages` are the paginated history files listed under submissions["filings"]["files"]; heavy filers
    (e.g. banks issuing thousands of prospectuses a year) push older 10-Ks out of the "recent" block.
    """
    filings = _ten_ks(submissions["filings"]["recent"], ticker, company, cik)
    for page in older_pages or []:
        filings += _ten_ks(page, ticker, company, cik)
    filings.sort(key=lambda f: f.report_date, reverse=True)
    return filings[:n]


def fetch_company(client: SecClient, ticker: str, cik: int, company: str, n: int) -> list[Filing]:
    out_dir = config.RAW_DIR / ticker
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = client.get(SUBMISSIONS_URL.format(cik=cik)).json()
    pages: list[dict] = []
    filings = select_10k(subs, ticker, company, cik, n)
    for page in subs["filings"].get("files", []):
        if len(filings) >= n:
            break
        pages.append(client.get(SUBMISSIONS_PAGE_URL.format(name=page["name"])).json())
        filings = select_10k(subs, ticker, company, cik, n, pages)
    if len(filings) < n:
        log.warning("%s: only %d 10-K filings found at CIK %d", ticker, len(filings), cik)
    for f in filings:
        html_path = out_dir / f"{f.fiscal_year}.htm"
        if not html_path.exists():
            log.info("download %s FY%s", ticker, f.fiscal_year)
            html_path.write_bytes(client.get(f.url).content)
        (out_dir / f"{f.fiscal_year}.json").write_text(json.dumps(asdict(f), indent=2), encoding="utf-8")
    facts_path = config.FACTS_DIR / f"{ticker}.json"
    if not facts_path.exists():
        config.FACTS_DIR.mkdir(parents=True, exist_ok=True)
        facts_path.write_bytes(client.get(FACTS_URL.format(cik=cik)).content)
    return filings


def fetch_all(tickers: tuple[str, ...] = config.TICKERS, n: int = config.FILINGS_PER_COMPANY) -> list[Filing]:
    client = SecClient()
    mapping = ticker_map(client)
    filings: list[Filing] = []
    for t in tickers:
        entity = config.CIK_OVERRIDES.get(t) or mapping.get(t)
        if entity is None:
            log.warning("ticker %s not found at SEC; skipped", t)
            continue
        cik, name = entity
        filings.extend(fetch_company(client, t, cik, name, n))
    return filings


def load_local_filings(raw_dir: Path = config.RAW_DIR) -> list[tuple[Filing, Path]]:
    """Filings already on disk, as (metadata, html path)."""
    out = []
    for meta in sorted(raw_dir.glob("*/*.json")):
        f = Filing(**json.loads(meta.read_text(encoding="utf-8")))
        html = meta.with_suffix(".htm")
        if html.exists():
            out.append((f, html))
    return out
