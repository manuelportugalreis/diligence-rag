"""Evaluate the section diff without an LLM.

Synthetic test: take a real Risk Factors section, apply known edits (remove, add paragraphs
from another company, rewrite paragraphs, reorder) and measure precision/recall of the
detected new / removed / modified sets. Real test: count YoY changes per company.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from ..embed import Embedder
from ..temporal import align, diff_section, section_paragraphs


@dataclass(frozen=True)
class Edit:
    after: list[str]
    added: set[str]
    removed: set[str]
    modified: set[str]  # the later-year text of rewritten paragraphs


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;])\s+", text) if s]


def rewrite(paragraph: str, donor_sentence: str, rng: random.Random) -> str:
    """Realistic edit: drop one sentence (if several) and insert a new one."""
    sents = _sentences(paragraph)
    if len(sents) > 2:
        sents.pop(rng.randrange(1, len(sents)))
    sents.insert(rng.randrange(1, len(sents) + 1), donor_sentence)
    return " ".join(sents)


def perturb(paras: list[str], donor: list[str], rng: random.Random,
            n_remove: int = 3, n_add: int = 3, n_modify: int = 4) -> Edit:
    idx = list(range(len(paras)))
    rng.shuffle(idx)
    removed_i = set(idx[:n_remove])
    modified_i = set(i for i in idx[n_remove:n_remove + n_modify] if len(_sentences(paras[i])) >= 2)
    donor_sents = [s for p in donor for s in _sentences(p) if len(s.split()) > 12]
    after, modified = [], set()
    for i, p in enumerate(paras):
        if i in removed_i:
            continue
        if i in modified_i and donor_sents:
            p = rewrite(p, rng.choice(donor_sents), rng)
            modified.add(p)
        after.append(p)
    added = rng.sample(donor, min(n_add, len(donor)))
    for p in added:
        after.insert(rng.randrange(len(after) + 1), p)
    # light reordering: swap a few neighbours (real filings move risks around)
    for _ in range(3):
        j = rng.randrange(max(1, len(after) - 1))
        after[j], after[j + 1] = after[j + 1], after[j]
    return Edit(after, set(added), {paras[i] for i in removed_i}, modified)


def _prf(pred: set[str], truth: set[str]) -> tuple[float, float]:
    tp = len(pred & truth)
    return (tp / len(pred) if pred else 1.0, tp / len(truth) if truth else 1.0)


def synthetic(embedder: Embedder, sections: list[tuple[str, int]], seed: int = 11) -> list[dict]:
    """sections: (ticker, year) pairs to perturb; the donor is the next company's section."""
    rng = random.Random(seed)
    rows = []
    for k, (ticker, year) in enumerate(sections):
        paras = list(section_paragraphs(ticker, year, "1A"))
        donor_t, donor_y = sections[(k + 1) % len(sections)]
        donor = list(section_paragraphs(donor_t, donor_y, "1A"))
        if len(paras) < 15 or len(donor) < 5:
            continue
        edit = perturb(paras, donor, rng)
        d = align(paras, edit.after, embedder)
        row = {"ticker": ticker, "year": year, "paragraphs": len(paras)}
        for name, pred, truth in (
            ("new", set(d.new), edit.added), ("removed", set(d.removed), edit.removed),
            ("modified", {m.after for m in d.modified}, edit.modified),
        ):
            p, r = _prf(pred, truth)
            row[f"{name}_precision"], row[f"{name}_recall"] = p, r
        rows.append(row)
    return rows


def real_changes(embedder: Embedder, pairs: list[tuple[str, int, int]]) -> list[dict]:
    rows = []
    for ticker, ya, yb in pairs:
        d = diff_section(ticker, ya, yb, embedder)
        total = d.unchanged + len(d.modified) + len(d.new)
        rows.append({"ticker": ticker, "from": ya, "to": yb, "paragraphs_to": total, "unchanged": d.unchanged,
                     "modified": len(d.modified), "new": len(d.new), "removed": len(d.removed)})
    return rows
