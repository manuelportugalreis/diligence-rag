import json

from diligence_rag.chunk import Chunk
from diligence_rag.generate import SYSTEM_ANSWER, Draft, draft_answer, format_sources
from diligence_rag.llm import FakeLLM
from diligence_rag.retrieve import Hit
from diligence_rag.verify import SYSTEM_VERIFY, audit, verify

SRC = "Total net revenue was $1,234 million in fiscal 2024, driven by higher widget volumes in Europe."
HITS = [Hit(Chunk("ACME-2024-7-0000", "ACME", "Acme Corp", 2024, "7", SRC), 1.0, 0.9)]


def test_format_sources_numbers_and_labels():
    out = format_sources(HITS)
    assert out.startswith("[S1] Acme Corp | ACME 10-K FY2024, Item 7")


def test_draft_answer_parses_json():
    llm = FakeLLM(lambda p, s: json.dumps({"answerable": True, "answer": "Revenue was $1,234 million [S1]."}))
    d = draft_answer(llm, "Revenue?", HITS)
    assert d.answerable and "[S1]" in d.text and llm.calls[0][1] == SYSTEM_ANSWER


def test_draft_handles_refusal_garbage_and_no_hits():
    assert not draft_answer(FakeLLM(lambda p, s: '{"answerable": false, "answer": ""}'), "q", HITS).answerable
    assert not draft_answer(FakeLLM(lambda p, s: "I cannot help"), "q", HITS).answerable
    llm = FakeLLM(lambda p, s: "{}")
    assert not draft_answer(llm, "q", []).answerable and llm.calls == []


def test_audit_accepts_grounded_claim():
    c = audit({"claim": "Acme revenue was $1.234 billion in fiscal 2024.", "sources": [1], "verdict": "supported",
               "quote": "Total net revenue was $1,234 million in fiscal 2024"}, [SRC])
    assert c.kept and c.reason == ""


def test_audit_rejects_bad_citation_fake_quote_and_invented_number():
    base = {"claim": "Revenue was $1,234 million.", "verdict": "supported", "quote": "Total net revenue was $1,234 million"}
    assert audit({**base, "sources": [2]}, [SRC]).reason == "bad_citation"
    assert audit({**base, "sources": ["x"]}, [SRC]).reason == "bad_citation"
    assert audit({**base, "sources": [1], "quote": "revenue tripled thanks to AI demand"}, [SRC]).reason == "quote_not_found"
    bad_num = audit({**base, "sources": [1], "claim": "Revenue was $2,000 million."}, [SRC])
    assert not bad_num.kept and bad_num.reason.startswith("number_not_in_source")
    assert audit({**base, "sources": [1], "verdict": "unsupported"}, [SRC]).reason == "judged_unsupported"
    assert audit({**base, "sources": [1], "verdict": "maybe"}, [SRC]).verdict == "unsupported"


def test_verify_removes_unsupported_claims_from_final_text():
    reply = {"claims": [
        {"claim": "Acme revenue was $1,234 million in fiscal 2024.", "sources": [1], "verdict": "supported",
         "quote": "Total net revenue was $1,234 million in fiscal 2024"},
        {"claim": "Acme expects revenue to double next year.", "sources": [1], "verdict": "supported",
         "quote": "revenue will double"},
    ]}
    llm = FakeLLM(lambda p, s: json.dumps(reply))
    draft = Draft("q", True, "Revenue was $1,234 million [S1]. It will double [S1].", HITS)
    v = verify(llm, draft)
    assert llm.calls[0][1] == SYSTEM_VERIFY
    assert v.support_ratio == 0.5
    assert v.final_text == "Acme revenue was $1,234 million in fiscal 2024. [S1]"
    assert [c.reason for c in v.claims] == ["", "quote_not_found"]


def test_verify_skips_unanswerable_and_survives_bad_json():
    assert verify(FakeLLM(lambda p, s: "{}"), Draft("q", False, "", HITS)).claims == []
    v = verify(FakeLLM(lambda p, s: "not json"), Draft("q", True, "x [S1].", HITS))
    assert v.claims == [] and v.support_ratio == 0.0 and v.final_text == ""


def test_audit_accepts_source_labels_written_like_the_prompt():
    # the sources are shown to the model as [S1], [S2]...; it sometimes echoes them back as strings
    claim = {"claim": "Revenue was $1,234 million.", "verdict": "supported", "quote": "Total net revenue was $1,234 million"}
    for label in ("S1", "[S1]", "1", 1):
        assert audit({**claim, "sources": [label]}, [SRC]).kept, label
    assert audit({**claim, "sources": ["S9"]}, [SRC]).reason == "bad_citation"


def test_audit_accepts_a_short_quote_when_it_is_a_figure():
    # a table cell such as "1,234" is the most precise evidence for a figure; prose still needs a real span
    fig = {"claim": "Revenue was $1,234 million.", "sources": [1], "verdict": "supported", "quote": "$1,234"}
    assert audit(fig, [SRC]).kept
    assert audit({**fig, "quote": "$9,999"}, [SRC]).reason == "quote_not_found"
    assert audit({**fig, "claim": "Volumes rose.", "quote": "widget"}, [SRC]).reason == "quote_not_found"


def test_audit_checks_each_part_of_an_elided_quote():
    claim = {"claim": "Revenue was $1,234 million, driven by Europe.", "sources": [1], "verdict": "supported"}
    ok = audit({**claim, "quote": "Total net revenue was $1,234 million [...] higher widget volumes in Europe"}, [SRC])
    assert ok.kept
    bad = audit({**claim, "quote": "Total net revenue was $1,234 million ... record demand in Asia"}, [SRC])
    assert bad.reason == "quote_not_found"


def test_draft_adds_the_net_income_convention_only_when_asked_about_net_income():
    llm = FakeLLM(lambda p, s: json.dumps({"answerable": True, "answer": "x [S1]."}))
    draft_answer(llm, "How much net income did Acme report for fiscal year 2024?", HITS)
    draft_answer(llm, "What was Acme's total revenue for fiscal year 2024?", HITS)
    assert "noncontrolling interests" in llm.calls[0][0]
    assert "noncontrolling interests" not in llm.calls[1][0]
