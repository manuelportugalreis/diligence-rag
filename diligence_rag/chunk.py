"""Chunking strategies (an ablation axis): fixed windows vs section-aware vs contextual headers."""
from __future__ import annotations

from dataclasses import dataclass

from . import config
from .parse import Section, paragraphs

STRATEGIES = ("fixed", "section", "section_ctx")
MAX_WORDS = 300
OVERLAP_WORDS = 50


@dataclass(frozen=True)
class DocMeta:
    ticker: str
    company: str
    fiscal_year: int


@dataclass(frozen=True)
class Chunk:
    id: str
    ticker: str
    company: str
    fiscal_year: int
    item: str
    text: str
    header: str = ""  # contextual header, prepended only for indexing

    @property
    def index_text(self) -> str:
        return f"{self.header}\n{self.text}" if self.header else self.text

    @property
    def label(self) -> str:
        return f"{self.ticker} 10-K FY{self.fiscal_year}, Item {self.item}"


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words] if words else []
    step = size - overlap
    return [words[i:i + size] for i in range(0, len(words) - overlap, step)]


def _fixed(meta: DocMeta, sections: list[Section]) -> list[Chunk]:
    tagged = [(w, s.item) for s in sections for w in s.text.split()]
    words = [w for w, _ in tagged]
    chunks = []
    step = MAX_WORDS - OVERLAP_WORDS
    for n, win in enumerate(_windows(words, MAX_WORDS, OVERLAP_WORDS)):
        item = tagged[n * step][1]
        chunks.append(Chunk(_cid(meta, item, n), meta.ticker, meta.company, meta.fiscal_year, item, " ".join(win)))
    return chunks


def _pack(paras: list[str]) -> list[str]:
    """Greedily pack whole paragraphs up to MAX_WORDS; split only oversized paragraphs."""
    out, buf, count = [], [], 0
    for p in paras:
        n = len(p.split())
        if n > MAX_WORDS:
            if buf:
                out.append("\n".join(buf))
                buf, count = [], 0
            out.extend(" ".join(w) for w in _windows(p.split(), MAX_WORDS, OVERLAP_WORDS))
            continue
        if count + n > MAX_WORDS and buf:
            out.append("\n".join(buf))
            buf, count = [], 0
        buf.append(p)
        count += n
    if buf:
        out.append("\n".join(buf))
    return out


def _section(meta: DocMeta, sections: list[Section], contextual: bool) -> list[Chunk]:
    chunks = []
    for s in sections:
        title = config.SECTION_TITLES.get(s.item, s.title)
        header = f"{meta.company} ({meta.ticker}) | 10-K fiscal year {meta.fiscal_year} | Item {s.item} {title}"
        for n, text in enumerate(_pack(paragraphs(s.text))):
            chunks.append(Chunk(
                _cid(meta, s.item, n), meta.ticker, meta.company, meta.fiscal_year,
                s.item, text, header if contextual else "",
            ))
    return chunks


def _cid(meta: DocMeta, item: str, n: int) -> str:
    return f"{meta.ticker}-{meta.fiscal_year}-{item}-{n:04d}"


def chunk_filing(meta: DocMeta, sections: list[Section], strategy: str) -> list[Chunk]:
    if strategy == "fixed":
        return _fixed(meta, sections)
    if strategy == "section":
        return _section(meta, sections, contextual=False)
    if strategy == "section_ctx":
        return _section(meta, sections, contextual=True)
    raise ValueError(f"unknown chunking strategy {strategy!r}; use one of {STRATEGIES}")
