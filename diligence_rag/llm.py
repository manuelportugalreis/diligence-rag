"""LLM access: Gemini client with disk cache, rate limiting, retries and token accounting."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False

    def cost_usd(self) -> float | None:
        price = config.price_per_mtok(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


class LLM(Protocol):
    def complete(self, prompt: str, *, system: str = "", model: str | None = None, json_mode: bool = True) -> LLMResult: ...


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider's daily request quota is used up; retrying today is pointless."""


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences, surrounding prose and a one-item list."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"model did not return JSON: {text[:200]!r}") from None
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"malformed JSON from model: {text[:200]!r}") from exc
    if isinstance(data, list) and len(data) == 1:
        data = data[0]  # some open models wrap the object in a list
    if not isinstance(data, dict):
        raise LLMError(f"expected a JSON object from model: {text[:200]!r}")
    return data


class Cache:
    def __init__(self, path: Path = config.CACHE_DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by evaluation worker threads; every access goes through the lock.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, text TEXT, model TEXT, "
            "in_tok INTEGER, out_tok INTEGER, latency REAL)"
        )

    @staticmethod
    def key(*parts: object) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> LLMResult | None:
        with self._lock:
            row = self._db.execute(
                "SELECT text, model, in_tok, out_tok, latency FROM cache WHERE key=?", (key,)
            ).fetchone()
        return LLMResult(row[0], row[1], row[2], row[3], row[4], cached=True) if row else None

    def put(self, key: str, r: LLMResult) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?)",
                (key, r.text, r.model, r.input_tokens, r.output_tokens, r.latency_s),
            )
            self._db.commit()


class GeminiLLM:
    MAX_RETRIES = 6

    def __init__(self, cache: Cache | None = None, default_model: str | None = None):
        from google import genai

        self._client = genai.Client(api_key=config.gemini_key())
        self._cache = cache or Cache()
        self._default = default_model or config.model_small()
        self._interval = config.llm_min_interval_s()
        # Per-model pacing shared by threads: each model has its own requests-per-minute quota.
        self._pace_lock = threading.Lock()
        self._next_slot: dict[str, float] = {}

    def complete(self, prompt: str, *, system: str = "", model: str | None = None, json_mode: bool = True) -> LLMResult:
        model = model or self._default
        key = Cache.key(model, system, prompt, json_mode)
        hit = self._cache.get(key)
        if hit:
            return hit
        result = self._call(prompt, system, model, json_mode)
        self._cache.put(key, result)
        return result

    def _call(self, prompt: str, system: str, model: str, json_mode: bool) -> LLMResult:
        from google.genai import errors, types

        cfg = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=0.0,
            response_mime_type="application/json" if json_mode else "text/plain",
            # 2.5-family models accept budget 0 (no hidden reasoning tokens); others keep defaults.
            thinking_config=types.ThinkingConfig(thinking_budget=0) if model.startswith("gemini-2.5") else None,
        )
        for attempt in range(self.MAX_RETRIES):
            self._wait_turn(model)
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(model=model, contents=prompt, config=cfg)
            except (errors.ClientError, errors.ServerError) as exc:
                code = getattr(exc, "code", None)
                if code == 429 and "PerDay" in str(exc):
                    # A daily quota does not recover in minutes: stop now; cached work resumes tomorrow.
                    raise QuotaExhausted(f"daily quota exhausted for {model}") from exc
                if code in (429, 500, 503) and attempt < self.MAX_RETRIES - 1:
                    backoff = min(90, 10 * 2 ** attempt)
                    log.warning("Gemini %s, retrying in %ss", code, backoff)
                    time.sleep(backoff)
                    continue
                raise LLMError(f"Gemini call failed: {exc}") from exc
            usage = resp.usage_metadata
            return LLMResult(
                text=resp.text or "",
                model=model,
                input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                # thinking tokens are billed as output
                output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0)
                + int(getattr(usage, "thoughts_token_count", 0) or 0),
                latency_s=time.perf_counter() - t0,
            )
        raise LLMError("Gemini retries exhausted")

    def _wait_turn(self, model: str) -> None:
        """Reserve the next start slot for this model, so threads never exceed its pace."""
        with self._pace_lock:
            now = time.monotonic()
            start = max(now, self._next_slot.get(model, 0.0))
            self._next_slot[model] = start + self._interval
        if start > now:
            time.sleep(start - now)


class FakeLLM:
    """Test double: a function maps (prompt, system) to the reply text."""

    def __init__(self, responder: Callable[[str, str], str]):
        self._responder = responder
        self.calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, *, system: str = "", model: str | None = None, json_mode: bool = True) -> LLMResult:
        self.calls.append((prompt, system))
        text = self._responder(prompt, system)
        return LLMResult(text, model or "fake", len(prompt) // 4, len(text) // 4, 0.0)
