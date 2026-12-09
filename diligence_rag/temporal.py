"""Temporal RAG: semantic diff of the same 10-K section across fiscal years.

Paragraphs of year A and year B are aligned one-to-one (dense similarity, with a lexical
fallback), then classified as unchanged / modified / new / removed. The LLM only
summarises the diff; every sentence of the summary goes through claim verification.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import config
from .chunk import Chunk
from .embed import Embedder
from .generate import Draft
from .llm import LLM, LLMResult, parse_json
from .parse import extract_sections, paragraphs
from .retrieve import Hit
from .verify import Verification, verify

DENSE_MATCH = 0.88
LEXICAL_MATCH = 0.55
UNCHANGED = 0.985
TEMPORAL_RE = re.compile(
    r"\b(chang\w*|new|added|removed|dropped|evolv\w*|compared|versus|vs\.?|differ\w*|since)\b", re.I
)


@dataclass(frozen=True)
class Modified:
    before: str
    after: str
    similarity: float
    added_text: str


@dataclass(frozen=True)
class SectionDiff:
    ticker: str
    item: str
    year_a: int
    year_b: int
    new: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    modified: list[Modified] = field(default_factory=list)
    unchanged: int = 0


def is_temporal(question: str, years: tuple[int, ...]) -> bool:
    return len(years) >= 2 or (bool(TEMPORAL_RE.search(question)) and "risk" in question.lower())


def lexical_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def added_words(before: str, after: str) -> str:
    sm = difflib.SequenceMatcher(None, before.split(), after.split(), autojunk=False)
    words = after.split()
    parts = [" ".join(words[j1:j2]) for op, _, _, j1, j2 in sm.get_opcodes() if op in ("insert", "replace")]
    return " ... ".join(p for p in parts if len(p.split()) >= 3)


def align(paras_a: list[str], paras_b: list[str], embedder: Embedder) -> SectionDiff:
    """One-to-one greedy alignment by descending similarity."""
    if not paras_a or not paras_b:
        return SectionDiff("", "", 0, 0, list(paras_b), list(paras_a))
    sim = embedder.embed_docs(paras_b) @ embedder.embed_docs(paras_a).T
    pairs = sorted(((sim[i, j], i, j) for i in range(len(paras_b)) for j in range(len(paras_a))), reverse=True)
    used_a, used_b, matches = set(), set(), []
    for s, i, j in pairs:
        if i in used_b or j in used_a:
            continue
        if s < DENSE_MATCH and lexical_ratio(paras_a[j], paras_b[i]) < LEXICAL_MATCH:
            continue
        used_a.add(j)
        used_b.add(i)
        matches.append((float(s), i, j))
    modified, unchanged = [], 0
    for s, i, j in matches:
        if s >= UNCHANGED or _same(paras_a[j], paras_b[i]):
            unchanged += 1
        else:
            modified.append(Modified(paras_a[j], paras_b[i], s, added_words(paras_a[j], paras_b[i])))
    modified.sort(key=lambda m: m.similarity)
    new = [paras_b[i] for i in range(len(paras_b)) if i not in used_b]
    removed = [paras_a[j] for j in range(len(paras_a)) if j not in used_a]
    return SectionDiff("", "", 0, 0, new, removed, modified, unchanged)


def _same(a: str, b: str) -> bool:
    return re.sub(r"\W+", "", a.lower()) == re.sub(r"\W+", "", b.lower())


@lru_cache(maxsize=64)
def section_paragraphs(ticker: str, year: int, item: str) -> tuple[str, ...]:
    path = config.RAW_DIR / ticker / f"{year}.htm"
    if not path.exists():
        return ()
    for s in extract_sections(path.read_bytes(), (item,)):
        if s.item == item:
            return tuple(paragraphs(s.text, min_chars=120))
    return ()


def diff_section(ticker: str, year_a: int, year_b: int, embedder: Embedder, item: str = "1A") -> SectionDiff:
    d = align(list(section_paragraphs(ticker, year_a, item)), list(section_paragraphs(ticker, year_b, item)), embedder)
    return SectionDiff(ticker, item, year_a, year_b, d.new, d.removed, d.modified, d.unchanged)


SYSTEM_DIFF = """You are a due-diligence analyst. You receive a machine-computed diff of a 10-K section
between two fiscal years: NEW paragraphs [N#], REMOVED paragraphs [R#] and MODIFIED paragraphs [M#]
(shown as the later-year text). Summarise the most material changes for an investor in 3 to 6 sentences.
Use only the provided paragraphs. Every sentence must end with its citations like [N1] or [M2].
Reply with JSON only: {"answerable": true or false, "answer": "..."}"""


def _pseudo_hits(d: SectionDiff, limit: int) -> tuple[list[Hit], list[str]]:
    groups = [
        ("N", d.new[:limit], d.year_b), ("M", [m.after for m in d.modified[:limit]], d.year_b),
        ("R", d.removed[:limit], d.year_a),
    ]
    hits, tags = [], []
    for tag, texts, year in groups:
        for n, text in enumerate(texts, 1):
            chunk = Chunk(f"{d.ticker}-{year}-{d.item}-{tag}{n}", d.ticker, d.ticker, year, d.item, text)
            hits.append(Hit(chunk, 1.0, 1.0))
            tags.append(f"{tag}{n}")
    return hits, tags


@dataclass(frozen=True)
class DiffAnswer:
    diff: SectionDiff
    draft: Draft
    verification: Verification
    tags: list[str]
    calls: list[LLMResult]


def summarise_diff(llm: LLM, question: str, d: SectionDiff, model: str | None = None, limit: int = 6) -> DiffAnswer:
    hits, tags = _pseudo_hits(d, limit)
    if not hits:
        empty = Draft(question, False, "", [])
        return DiffAnswer(d, empty, Verification([]), [], [])
    blocks = "\n\n".join(f"[{t}] (FY{h.chunk.fiscal_year})\n{h.chunk.text[:1800]}" for t, h in zip(tags, hits))
    header = f"{d.ticker} 10-K Item {d.item}: FY{d.year_a} -> FY{d.year_b}. {d.unchanged} paragraphs unchanged."
    result = llm.complete(f"{header}\n\n{blocks}\n\nQUESTION: {question}", system=SYSTEM_DIFF, model=model)
    data = parse_json(result.text)
    text = str(data.get("answer", "")).strip()
    # Re-label [N1]/[M1]/[R1] to positional [S#] so the generic verifier can audit the summary.
    for pos, tag in enumerate(tags, 1):
        text = text.replace(f"[{tag}]", f"[S{pos}]")
    draft = Draft(question, bool(data.get("answerable")) and bool(text), text, hits, [result])
    ver = verify(llm, draft, model=model)
    return DiffAnswer(d, draft, ver, tags, [result, *ver.calls])

