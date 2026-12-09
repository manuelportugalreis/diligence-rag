"""10-K HTML -> clean text -> standard Items (1, 1A, 7, 7A) -> paragraphs."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = ("p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table")
ITEM_RE = re.compile(r"^item\s*(\d{1,2}[a-c]?)\s*[\.\:\-–—]?\s*(.{0,150})$", re.IGNORECASE)
HEADING_MAX_CHARS = 140
PAGE_FURNITURE_RE = re.compile(r"\d{1,3}|(?:financial )?table of contents", re.I)  # page numbers, back-links


@dataclass(frozen=True)
class Section:
    item: str  # "1A"
    title: str
    text: str


def html_to_text(html: str | bytes) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    for cell in soup.find_all(["td", "th"]):
        cell.append(" | ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append(BREAK)
    text = soup.get_text(separator="")
    return normalize(text)


BREAK = ""  # private-use sentinel: source newlines inside a <p> are just spaces


def normalize(text: str) -> str:
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"\s+", " ", text)
    lines = []
    for raw in text.split(BREAK):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        line = re.sub(r"(\|\s*){2,}", "| ", line).strip(" |")
        if line and not re.fullmatch(r"[\$\(\)%\-\s\|]*", line) and not PAGE_FURNITURE_RE.fullmatch(line):
            lines.append(line)
    return "\n".join(lines)


STUB_CHARS = 2000  # an Item shorter than this is usually "Reference is made to the section entitled ..."
# Items some issuers (banks, Exxon) publish under the annual-report heading instead of "Item N".
CROSS_REF_HEADINGS = {
    "7": re.compile(r"management.s discussion and analysis(?: of financial condition and results of operations)?[\.:]?", re.I),
}
SECTION_END_RE = re.compile(r"(?:management.s report on internal control|report of independent registered public accounting firm).{0,80}", re.I)


@dataclass
class _Run:
    start: int
    item: str
    title: str
    repeats: set[int]


def _item_heads(lines: list[str]) -> list[tuple[int, str, str]]:
    heads = []  # (line index, item, title)
    for i, line in enumerate(lines):
        m = ITEM_RE.match(line) if len(line) <= 200 else None
        if m:
            heads.append((i, m.group(1).upper(), m.group(2).strip(" .")))
    return heads


def split_items(text: str) -> list[Section]:
    """Find 'Item N.' headings; for each item keep its longest span.

    The table of contents repeats every heading with a tiny span, so the longest occurrence is the real
    section. Running page headers ("Item 1A" atop every page) repeat the current item: they are merged into
    one span and dropped from the body.
    """
    lines = text.split("\n")
    runs: list[_Run] = []
    for i, item, title in _item_heads(lines):
        if runs and runs[-1].item == item:
            runs[-1].repeats.add(i)
            runs[-1].title = runs[-1].title or title
        else:
            runs.append(_Run(i, item, title, set()))
    best: dict[str, tuple[int, str, list[str]]] = {}  # item -> (chars, title, body lines)
    for k, run in enumerate(runs):
        end = runs[k + 1].start if k + 1 < len(runs) else len(lines)
        body = [lines[j] for j in range(run.start + 1, end) if j not in run.repeats]
        chars = sum(map(len, body))
        if run.item not in best or chars > best[run.item][0]:
            best[run.item] = (chars, run.title, body)
    return [Section(item, title, "\n".join(body).strip()) for item, (_, title, body) in best.items() if any(body)]


def cross_referenced(text: str, heading: re.Pattern) -> str | None:
    """Section published under its annual-report heading, e.g. the MD&A of a 10-K whose Item 7 only points to it.

    Candidate starts are lines equal to the heading (incl. running page headers); a candidate's span runs to the
    next auditor/internal-control report heading and must not contain any 'Item N' heading (that would be the
    table of contents). The longest valid span wins; repeated heading lines are dropped from the body.
    """
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if len(ln) <= HEADING_MAX_CHARS and heading.fullmatch(ln)]
    ends = [i for i, ln in enumerate(lines) if len(ln) <= HEADING_MAX_CHARS and SECTION_END_RE.fullmatch(ln)]
    item_lines = [i for i, _, _ in _item_heads(lines)]
    repeats = set(starts)
    best: tuple[int, list[str]] | None = None
    for s in starts:
        e = next((x for x in ends if x > s), len(lines))
        if any(s < j < e for j in item_lines):
            continue
        body = [lines[j] for j in range(s + 1, e) if j not in repeats]
        chars = sum(map(len, body))
        if best is None or chars > best[0]:
            best = (chars, body)
    return "\n".join(best[1]).strip() if best and best[0] >= STUB_CHARS else None


def extract_sections(html: str | bytes, keep: tuple[str, ...]) -> list[Section]:
    text = html_to_text(html)
    found = {s.item: s for s in split_items(text) if s.item in keep}
    for item, heading in CROSS_REF_HEADINGS.items():
        if item in keep and len(found[item].text if item in found else "") < STUB_CHARS:
            body = cross_referenced(text, heading)
            if body:
                found[item] = Section(item, "Management's Discussion and Analysis (cross-referenced)", body)
    if not found:  # non-standard layout (e.g. cross-reference index): keep the whole filing
        return [Section("FULL", "Full filing", text)]
    return [found[k] for k in keep if k in found]


def paragraphs(text: str, min_chars: int = 40) -> list[str]:
    """Lines are blocks; short heading-like lines are glued to the next paragraph."""
    out: list[str] = []
    pending = ""
    for line in text.split("\n"):
        if len(line) <= HEADING_MAX_CHARS and not line.endswith((".", ";", ":")):
            pending = f"{pending} {line}".strip() if pending else line
            continue
        para = f"{pending}\n{line}" if pending else line
        pending = ""
        out.append(para)
    if pending:
        out.append(pending)
    return [p for p in out if len(p) >= min_chars]
