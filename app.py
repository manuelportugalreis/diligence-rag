"""Streamlit demo: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from diligence_rag import config
from diligence_rag.cli import POLICY, ROUTER
from diligence_rag.pipeline import PRESETS
from diligence_rag.router import Router, classify

st.set_page_config(page_title="DiligenceRAG", layout="wide")

EXAMPLES = (
    "What was Nike's total revenue for fiscal year 2025?",
    "How does Boeing describe the risks from its supply chain?",
    "What new risk factors did NVIDIA add in its latest 10-K?",
    "What was Netflix's subscriber churn last year?",
)


@st.cache_resource(show_spinner="Loading models and index...")
def engine():
    from diligence_rag.abstain import Policy
    from diligence_rag.embed import FastEmbedEmbedder, FastEmbedReranker
    from diligence_rag.llm import GeminiLLM
    from diligence_rag.pipeline import Engine

    return Engine(GeminiLLM(), FastEmbedEmbedder(), FastEmbedReranker(), Policy.load(POLICY))


def show_answer(ans, index) -> None:
    if ans.answered:
        st.success(ans.text)
    else:
        st.warning("Not enough verified evidence in the indexed filings to answer reliably. "
                   "In diligence, a gap is cheaper than a wrong figure.")
    tin, tout = ans.tokens
    cost = f"${ans.cost_usd:.5f}" if ans.cost_usd is not None else "n/a"
    c = st.columns(5)
    c[0].metric("route", ans.route)
    c[1].metric("confidence", f"{ans.confidence:.2f}")
    c[2].metric("tokens in/out", f"{tin}/{tout}")
    c[3].metric("cost", cost)
    c[4].metric("latency", f"{ans.latency_s:.1f}s")
    if ans.claims:
        st.subheader("Claim-level verification")
        st.dataframe([{"kept": "yes" if cl.kept else "no", "claim": cl.text,
                       "sources": ", ".join(f"S{s}" for s in cl.sources), "reason removed": cl.reason,
                       "supporting quote": cl.quote} for cl in ans.claims], use_container_width=True)
    if ans.draft and ans.draft != ans.text:
        with st.expander("Unverified draft (what a plain RAG would have shown)"):
            st.write(ans.draft)
    st.subheader("Sources")
    for n, cid in enumerate(ans.sources, 1):
        chunk = index.chunks[index.by_id[cid]] if cid in index.by_id else None
        with st.expander(f"[S{n}] {chunk.label if chunk else cid}"):
            st.write(chunk.text if chunk else "(temporal diff paragraph)")


def ask_tab() -> None:
    router = Router.load(ROUTER)
    choice = st.selectbox("Pipeline", ["auto (cost router)", *PRESETS])
    q = st.text_input("Question about the indexed 10-K filings", EXAMPLES[0])
    st.caption("Try: " + " | ".join(EXAMPLES[1:]))
    if st.button("Ask", type="primary") and q.strip():
        name = router.route(q) if choice.startswith("auto") else choice
        st.caption(f"question type: {classify(q)} -> pipeline: {name}")
        with st.spinner("Retrieving, drafting, verifying..."):
            ans = engine().ask(q, PRESETS[name])
        show_answer(ans, engine().retriever(PRESETS[name].chunking).index)


def diff_tab() -> None:
    from diligence_rag.temporal import diff_section

    index = engine().retriever("section_ctx").index
    companies = index.companies()
    ticker = st.selectbox("Company", sorted(companies), format_func=lambda t: f"{t} - {companies[t]}")
    years = index.years(ticker)
    if len(years) < 2:
        st.info("Need at least two fiscal years for this company.")
        return
    c1, c2 = st.columns(2)
    ya = c1.selectbox("From", years[:-1], index=len(years) - 2)
    yb = c2.selectbox("To", [y for y in years if y > ya])
    d = diff_section(ticker, ya, yb, engine().embedder)
    m = st.columns(4)
    m[0].metric("unchanged", d.unchanged)
    m[1].metric("modified", len(d.modified))
    m[2].metric("new", len(d.new))
    m[3].metric("removed", len(d.removed))
    if st.button("Summarise the material changes (verified)"):
        q = f"What changed in {ticker}'s risk factors between FY{ya} and FY{yb}?"
        with st.spinner("Summarising and verifying..."):
            show_answer(engine().ask(q, PRESETS["verified"]), index)
    for title, paras in (("New risk paragraphs", d.new), ("Removed risk paragraphs", d.removed)):
        with st.expander(f"{title} ({len(paras)})"):
            for p in paras:
                st.markdown(f"- {p}")
    with st.expander(f"Modified paragraphs ({len(d.modified)}), most changed first"):
        for mod in d.modified:
            st.markdown(f"**similarity {mod.similarity:.2f}** | added: _{mod.added_text or '(wording only)'}_")
            st.write(mod.after)


def eval_tab() -> None:
    report = config.REPORTS_DIR / "EVAL_REPORT.md"
    if not report.exists():
        st.info("Run the evaluation first: python -m diligence_rag report")
        return
    for line in report.read_text(encoding="utf-8").split("\n\n"):
        if line.startswith("!["):
            st.image(str(config.REPORTS_DIR / line[line.index("(") + 1:line.index(")")]))
        else:
            st.markdown(line)


st.title("DiligenceRAG")
st.caption("Due-diligence Q&A over SEC 10-K filings: every claim is checked against a verbatim quote, "
           "figures are cross-checked, and the system abstains when the evidence is thin.")
tab1, tab2, tab3 = st.tabs(["Ask", "Compare years", "Evaluation"])
with tab1:
    ask_tab()
with tab2:
    diff_tab()
with tab3:
    eval_tab()
