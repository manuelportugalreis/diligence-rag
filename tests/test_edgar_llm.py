import json

import pytest

from diligence_rag import config, edgar
from diligence_rag.llm import Cache, LLMError, LLMResult, parse_json

SUBS = {"filings": {"recent": {
    "form": ["10-Q", "10-K", "10-K/A", "10-K", "10-K", "10-K"],
    "accessionNumber": ["a0", "a1", "a2", "a3", "a4", "a5"],
    "reportDate": ["2025-03-31", "2024-12-31", "2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31"],
    "filingDate": ["2025-05-01", "2025-02-01", "2025-03-01", "2024-02-01", "2023-02-01", "2022-02-01"],
    "primaryDocument": ["q.htm", "k24.htm", "ka.htm", "k23.htm", "k22.htm", "k21.htm"],
}}}


def test_select_10k_excludes_amendments_and_sorts():
    filings = edgar.select_10k(SUBS, "ACME", "Acme Corp", 320193, 3)
    assert [f.accession for f in filings] == ["a1", "a3", "a4"]
    assert filings[0].fiscal_year == 2024
    assert filings[0].url == "https://www.sec.gov/Archives/edgar/data/320193/a1/k24.htm"


class FakeResp:
    def __init__(self, status: int, payload=None):
        self.status_code = status
        self._payload = payload
        self.content = json.dumps(payload).encode()

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.responses = list(responses)

    def get(self, url, timeout):
        return self.responses.pop(0)


def test_sec_client_retries_rate_limit(monkeypatch):
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    client = edgar.SecClient("test agent", FakeSession([FakeResp(429), FakeResp(200, {"ok": 1})]))
    assert client.get("u").json() == {"ok": 1}
    stuck = edgar.SecClient("test agent", FakeSession([FakeResp(429)] * 4))
    with pytest.raises(RuntimeError):
        stuck.get("u")


def test_ticker_map_and_fetch_company(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "FACTS_DIR", tmp_path / "facts")
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    session = FakeSession([FakeResp(200, {"0": {"ticker": "acme", "cik_str": 7, "title": "Acme"}}),
                           FakeResp(200, SUBS), FakeResp(200, "<html/>"), FakeResp(200, {"facts": {}})])
    client = edgar.SecClient("ua", session)
    assert edgar.ticker_map(client) == {"ACME": (7, "Acme")}
    filings = edgar.fetch_company(client, "ACME", 7, "Acme", 1)
    assert len(filings) == 1
    local = edgar.load_local_filings(tmp_path / "raw")
    assert local[0][0] == filings[0] and local[0][1].name == "2024.htm"
    assert (tmp_path / "facts" / "ACME.json").exists()


def test_fetch_company_pages_through_older_history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "FACTS_DIR", tmp_path / "facts")
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    recent = {"form": ["424B2", "10-K"], "accessionNumber": ["p0", "k25"], "reportDate": ["", "2025-12-31"],
              "filingDate": ["2026-03-01", "2026-02-15"], "primaryDocument": ["p.htm", "k25.htm"]}
    older = {"form": ["10-K", "10-K"], "accessionNumber": ["k24", "k23"], "reportDate": ["2024-12-31", "2023-12-31"],
             "filingDate": ["2025-02-15", "2024-02-15"], "primaryDocument": ["k24.htm", "k23.htm"]}
    subs = {"filings": {"recent": recent, "files": [{"name": "CIK0000000007-submissions-001.json"}]}}
    session = FakeSession([FakeResp(200, subs), FakeResp(200, older)] + [FakeResp(200, "<html/>")] * 2
                          + [FakeResp(200, {"facts": {}})])
    filings = edgar.fetch_company(edgar.SecClient("ua", session), "BANK", 7, "Bank", 2)
    assert [f.accession for f in filings] == ["k25", "k24"]


def test_fetch_all_uses_cik_override(monkeypatch):
    calls = []
    monkeypatch.setattr(edgar, "SecClient", lambda: None)
    monkeypatch.setattr(edgar, "ticker_map", lambda c: {"XOM": (1, "New Holding Co")})
    monkeypatch.setattr(edgar, "fetch_company", lambda c, t, cik, name, n: calls.append((t, cik)) or [])
    monkeypatch.setattr(config, "CIK_OVERRIDES", {"XOM": (34088, "Exxon Mobil Corp")})
    edgar.fetch_all(("XOM", "NOPE"), 1)
    assert calls == [("XOM", 34088)]


def test_config_requires_secrets(monkeypatch):
    monkeypatch.delenv("SEC_CONTACT", raising=False)
    with pytest.raises(RuntimeError):
        config.sec_user_agent()
    monkeypatch.setenv("SEC_CONTACT", "not-an-email")
    with pytest.raises(RuntimeError):
        config.sec_user_agent()
    monkeypatch.setenv("SEC_CONTACT", "a@b.org")
    assert config.sec_user_agent().endswith("a@b.org")


def test_prices_from_env(monkeypatch):
    monkeypatch.setenv("PRICE_m1", "0.10,0.40")
    r = LLMResult("x", "m1", 1_000_000, 500_000, 0.1)
    assert r.cost_usd() == pytest.approx(0.30)
    assert LLMResult("x", "unpriced-model", 1, 1, 0).cost_usd() is None
    monkeypatch.setenv("PRICE_bad", "cheap")
    with pytest.raises(RuntimeError):
        config.price_per_mtok("bad")


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope this helps') == {"a": 2}
    with pytest.raises(LLMError):
        parse_json("no json here")
    with pytest.raises(LLMError):
        parse_json("{broken: }")


def test_cache_roundtrip(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    key = Cache.key("m", "sys", "prompt", True)
    assert cache.get(key) is None
    cache.put(key, LLMResult("hi", "m", 3, 4, 0.5))
    hit = cache.get(key)
    assert hit.text == "hi" and hit.cached and hit.input_tokens == 3


def test_parse_json_unwraps_single_item_list_and_rejects_non_objects():
    import pytest as _pytest

    from diligence_rag.llm import LLMError, parse_json

    assert parse_json('[{"a": 1}]') == {"a": 1}
    with _pytest.raises(LLMError):
        parse_json("[1, 2]")
