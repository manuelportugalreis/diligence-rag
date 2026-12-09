"""Hybrid index: BM25 (lexical) + dense vectors, persisted per chunking strategy."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .chunk import Chunk, DocMeta, chunk_filing
from .embed import Embedder
from .parse import extract_sections

log = logging.getLogger(__name__)

STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "we our us which".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors are misaligned")
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks]) if chunks else None
        self.by_id = {c.id: i for i, c in enumerate(chunks)}

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> Index:
        return cls(chunks, embedder.embed_docs([c.index_text for c in chunks]))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(asdict(c)) + "\n")
        np.save(directory / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, directory: Path) -> Index:
        if not (directory / "chunks.jsonl").exists():
            raise FileNotFoundError(f"No index at {directory}. Run: python -m diligence_rag build")
        with (directory / "chunks.jsonl").open(encoding="utf-8") as fh:
            chunks = [Chunk(**json.loads(line)) for line in fh]
        return cls(chunks, np.load(directory / "vectors.npy"))

    def companies(self) -> dict[str, str]:
        return {c.ticker: c.company for c in self.chunks}

    def years(self, ticker: str | None = None) -> list[int]:
        return sorted({c.fiscal_year for c in self.chunks if ticker in (None, c.ticker)})


def chunk_corpus(filings, strategy: str) -> list[Chunk]:
    """filings: iterable of (Filing, html_path)."""
    chunks: list[Chunk] = []
    for f, html_path in filings:
        sections = extract_sections(html_path.read_bytes(), config.SECTIONS_KEPT)
        items = ",".join(s.item for s in sections)
        log.info("%s FY%s sections: %s", f.ticker, f.fiscal_year, items)
        chunks.extend(chunk_filing(DocMeta(f.ticker, f.company, f.fiscal_year), sections, strategy))
    return chunks


def index_dir(strategy: str) -> Path:
    return config.INDEX_DIR / strategy
