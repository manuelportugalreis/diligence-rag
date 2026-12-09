"""Central configuration. Secrets come from .env, never from the repository."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
FACTS_DIR = DATA / "facts"
INDEX_DIR = DATA / "index"
EVAL_DIR = DATA / "eval"
CACHE_DB = DATA / "cache" / "llm.sqlite"
REPORTS_DIR = ROOT / "reports"

load_dotenv(ROOT / ".env")

# Corpus: sector-diverse large caps, three most recent 10-K filings each.
TICKERS = (
    "AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "JPM", "JNJ", "PFE",
    "XOM", "WMT", "KO", "NKE", "DIS", "BA", "CAT",
)
FILINGS_PER_COMPANY = 3
# Tickers whose SEC ticker mapping points to an entity without the 10-K history. In 2026 "XOM" maps to
# ExxonMobil Holdings Corp (no 10-K filed yet); the annual reports are under Exxon Mobil Corp, CIK 34088.
CIK_OVERRIDES: dict[str, tuple[int, str]] = {"XOM": (34088, "Exxon Mobil Corp")}
SECTIONS_KEPT = ("1", "1A", "7", "7A")
SECTION_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "Management's Discussion and Analysis",
    "7A": "Market Risk Disclosures",
}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

SEC_MIN_INTERVAL_S = 0.15  # SEC fair-access policy: at most 10 requests per second.


def _require(name: str, hint: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name} in .env. {hint}")
    return value


def sec_user_agent() -> str:
    contact = _require("SEC_CONTACT", "SEC requires a contact email in the User-Agent.")
    if "@" not in contact:
        raise RuntimeError("SEC_CONTACT must be an email address.")
    return f"DiligenceRAG research project {contact}"


def gemini_key() -> str:
    return _require("GEMINI_API_KEY", "Create one at https://aistudio.google.com/apikey.")


def model_small() -> str:
    return os.getenv("GEMINI_MODEL_SMALL", "gemini-3.5-flash-lite")


def model_large() -> str:
    return os.getenv("GEMINI_MODEL_LARGE", "gemini-3.5-flash")


def model_judge() -> str:
    """Grades narrative answers and audits faithfulness; defaults to the large model."""
    return os.getenv("GEMINI_MODEL_JUDGE", "") or model_large()


def eval_workers() -> int:
    """Concurrent evaluation threads; the LLM client still paces requests per model."""
    return max(1, int(os.getenv("EVAL_WORKERS", "4")))


def llm_min_interval_s() -> float:
    """Free tier is rate limited per minute; space calls out (default ~12 RPM)."""
    return float(os.getenv("LLM_MIN_INTERVAL_S", "5"))


def price_per_mtok(model: str) -> tuple[float, float] | None:
    """(input, output) USD per million tokens, from .env, e.g. PRICE_gemini-2.5-flash=0.30,2.50.

    Returns None when unset: reports then show tokens only instead of guessing prices.
    """
    raw = os.getenv(f"PRICE_{model}", "").strip()
    if not raw:
        return None
    try:
        inp, out = (float(x) for x in raw.split(","))
    except ValueError as exc:
        raise RuntimeError(f"PRICE_{model} must look like '0.10,0.40'") from exc
    return inp, out
