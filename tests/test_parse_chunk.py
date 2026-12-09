import pytest

from diligence_rag import config
from diligence_rag.chunk import MAX_WORDS, OVERLAP_WORDS, DocMeta, _pack, _windows, chunk_filing
from diligence_rag.parse import extract_sections, html_to_text, paragraphs, split_items

META = DocMeta("ACME", "Acme Corp", 2024)


def test_hidden_xbrl_header_is_removed(html_2024):
    assert "HIDDEN XBRL HEADER" not in html_to_text(html_2024)


def test_longest_span_wins_over_table_of_contents(html_2024):
    sections = {s.item: s for s in split_items(html_to_text(html_2024))}
    assert "single supplier in Taiwan" in sections["1A"].text
    assert "Risk Factors" in sections["1A"].title


def test_extract_keeps_only_requested_items(html_2024):
    items = [s.item for s in extract_sections(html_2024, config.SECTIONS_KEPT)]
    assert items == ["1", "1A", "7"]


def test_running_page_headers_do_not_split_a_section():
    body = "".join(f"<p>Item 1A</p><p>{f'Risk paragraph number {n} explains a material uncertainty. ' * 5}</p>" for n in range(6))
    html = (f"<p>Item 1.</p><p>Item 1A.</p><p>Item 7.</p><p>Item 1A</p><p>ITEM 1A. RISK FACTORS</p>{body}"
            "<p>Item 7. MD&amp;A</p><p>Short.</p>")
    risk = next(s for s in split_items(html_to_text(html)) if s.item == "1A")
    assert risk.title == "RISK FACTORS"
    assert all(f"number {n}" in risk.text for n in range(6)) and "Item 1A" not in risk.text


MDNA_LINE = "<p>Revenue rose because refining margins improved across all regions in the year. </p>"


def test_cross_referenced_mdna_is_recovered_and_toc_is_skipped():
    head = "<p>MANAGEMENT&#8217;S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS</p>"
    html = ("<p>Item 1. Business</p><p>Management&#8217;s Discussion and Analysis</p><p>Item 1A. Risk Factors</p>"
            "<p>Competition is intense and could reduce our margins significantly over time.</p>"
            "<p>Item 7. MD&amp;A</p><p>Reference is made to the section entitled Management&#8217;s Discussion.</p>"
            f"<p>Item 8. Financial Statements</p><p>See the Financial Section.</p>{head}{MDNA_LINE * 20}{head}{MDNA_LINE * 20}"
            "<p>Report of Independent Registered Public Accounting Firm</p><p>Opinion on the statements follows here.</p>")
    sections = {s.item: s for s in extract_sections(html, ("1", "1A", "7"))}
    mdna = sections["7"].text
    assert "cross-referenced" in sections["7"].title
    assert mdna.count("refining margins") == 40 and "MANAGEMENT" not in mdna and "Opinion" not in mdna


def test_stub_item_kept_when_no_cross_reference_found():
    html = "<p>Item 7. MD&amp;A</p><p>See the annual report.</p><p>Item 8.</p><p>Statements.</p>"
    assert extract_sections(html, ("7",))[0].text == "See the annual report."


def test_nonstandard_layout_falls_back_to_full_text():
    sections = extract_sections("<p>Annual report without item headings.</p>", ("1A",))
    assert [s.item for s in sections] == ["FULL"]


def test_paragraphs_glue_headings_to_body(html_2024):
    risk = next(s for s in extract_sections(html_2024, ("1A",)))
    paras = paragraphs(risk.text)
    assert len(paras) == 4
    assert paras[0].startswith("Risk heading 1\nWe depend")


def test_section_chunks_never_cross_sections(html_2024):
    chunks = chunk_filing(META, extract_sections(html_2024, config.SECTIONS_KEPT), "section")
    assert {c.item for c in chunks} == {"1", "1A", "7"}
    assert all(c.header == "" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_contextual_header_used_only_for_indexing(html_2024):
    chunks = chunk_filing(META, extract_sections(html_2024, config.SECTIONS_KEPT), "section_ctx")
    c = next(c for c in chunks if c.item == "1A")
    assert "Item 1A Risk Factors" in c.header and "fiscal year 2024" in c.header
    assert c.index_text.startswith(c.header) and not c.text.startswith(c.header)
    assert c.label == "ACME 10-K FY2024, Item 1A"


def test_fixed_chunks_assign_item_of_window_start(html_2024):
    chunks = chunk_filing(META, extract_sections(html_2024, config.SECTIONS_KEPT), "fixed")
    assert chunks and chunks[0].item == "1"


def test_windows_overlap_and_cover():
    words = [str(i) for i in range(700)]
    wins = _windows(words, MAX_WORDS, OVERLAP_WORDS)
    assert wins[0][-OVERLAP_WORDS:] == wins[1][:OVERLAP_WORDS]
    assert wins[-1][-1] == "699"
    assert _windows([], 10, 2) == []


def test_pack_splits_oversized_paragraphs():
    big = " ".join(["w"] * (MAX_WORDS * 2))
    packed = _pack(["short one.", big, "tail."])
    assert packed[0] == "short one."
    assert all(len(p.split()) <= MAX_WORDS for p in packed)
    assert packed[-1] == "tail."


def test_unknown_strategy_rejected(html_2024):
    with pytest.raises(ValueError):
        chunk_filing(META, extract_sections(html_2024, config.SECTIONS_KEPT), "semantic")
