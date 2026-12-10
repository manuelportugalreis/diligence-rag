# DiligenceRAG

**Due-diligence Q&A over SEC 10-K filings that checks its own work: every claim is tied to a verbatim quote, every figure is cross-checked against the source, and the system says "I don't know" when the evidence is thin.**

> On 143 questions with ground truth from the companies' own XBRL data: **73.5% accuracy at a 4.2% wrong-answer rate** for the best pipeline, abstention on all 30 unanswerable questions (including 12 false-premise traps), and with claim verification **98.8% of the claims shown trace to a verbatim quote with matching figures**, the one gap between pipelines that holds up under a paired bootstrap. [Results](#results) · [full report](reports/EVAL_REPORT.md)

## The business problem

Analysts in private equity, strategy consulting and corporate development spend hours reading 10-Ks to answer questions like *"What drove revenue last year?"* or *"Which new risks did management add?"*. Generic RAG chatbots speed this up but fail in the way that matters most in diligence: they **state wrong figures confidently**. One invented number in an investment memo costs more than a hundred correct answers save.

So the design goal here is not "answer everything", it is **maximise useful answers while making wrong answers rare and visible**, and prove it with numbers.

## What is different from a standard RAG demo

| Capability | Standard RAG | DiligenceRAG |
|---|---|---|
| Grounding | "cite your sources" in the prompt | Each answer is split into atomic claims; a claim survives only if its **quote is found verbatim** in a cited source and **every figure in it is matched** (scale-aware: `$391.0 billion` = `391,035` in a $-millions table) |
| Unanswerable questions | answers anyway | **Calibrated abstention**: a model of P(correct \| evidence signals), threshold chosen to maximise utility (+1 right, -3 wrong, 0 abstain), reported with out-of-fold decisions only |
| Time | treats filings as a bag of chunks | **Temporal diff**: aligns the Risk Factors section across fiscal years and classifies paragraphs as new / removed / modified / unchanged; the LLM only summarises the diff, and that summary is verified too |
| Model choice | one model for everything | **Cost router** learned from eval data: per question type, the cheapest pipeline within 5% of the best utility (Pareto frontier) |
| Evaluation | a few hand-picked examples | Golden set where **ground truth for figures comes from the companies' own XBRL data** (SEC API), unanswerable questions are **verified absent**, plus retrieval ablations and a synthetic test of the diff with known edits |

## Architecture

```mermaid
flowchart LR
    Q[Question] --> S[Scope parser<br/>company + fiscal year]
    S -->|"what changed..."| T[Temporal diff<br/>paragraph alignment FY-1 vs FY]
    S --> R[Hybrid retrieval<br/>BM25 + dense, RRF, cross-encoder rerank]
    R --> G[Draft answer<br/>numbered sources, JSON]
    T --> G2[Summarise diff]
    G --> V[Claim verification<br/>LLM proposes claims + quotes]
    G2 --> V
    V --> D[Deterministic audit<br/>quote exists? figures grounded?]
    D --> A[Calibrated abstention gate]
    A --> O[Answer with kept claims<br/>or 'not enough evidence']
```

- **Corpus**: 15 sector-diverse large caps x 3 most recent 10-Ks, Items 1 (Business), 1A (Risk Factors), 7 (MD&A) and 7A, downloaded from SEC EDGAR (public, free; fair-access rate limit respected).
- **Local models (no API cost)**: `bge-small-en-v1.5` embeddings and `ms-marco-MiniLM-L-6` reranker via ONNX (`fastembed`).
- **LLMs (free tier)**: `gemini-3.5-flash-lite` answers and verifies; the open-weights `gemma-4-26b-a4b-it` is the "large" pipeline and the **independent judge/auditor** (a different model family from the generator, which limits self-preference bias in grading). Both are set in `.env`.
- **Reproducible and cheap to re-run**: every LLM call is cached on disk (SQLite), the evaluation is resumable, and it runs concurrently (`EVAL_WORKERS`) with per-model request pacing; an exhausted daily quota stops the run cleanly instead of burning retries.

## Results

143 questions over 15 companies × 3 fiscal years: 83 numeric with XBRL ground truth, 30 narrative, and 30 unanswerable (out-of-corpus years and companies, details verified absent, and 12 **false-premise** questions about a business line the company plausibly could have but does not report, such as Nike golf equipment or Pfizer animal health). Small model `gemini-3.5-flash-lite`; large model and independent judge/auditor `gemma-4-26b-a4b-it` (open weights, different family from the generator). Calibrated rows use out-of-fold decisions only.

| pipeline | accuracy (answerable) | wrong-answer rate | faithfulness | utility / q | tokens / q | latency p50 |
|---|---|---|---|---|---|---|
| naive (fixed chunks, dense, k=5) | 61.1% | **2.8%** | 89.8% | 0.399 | 2.6k | 1.1 s |
| hybrid + rerank + scope filter | **73.5%** | 4.2% | 86.5% | **0.455** | 2.6k | 10.2 s |
| + claim verification, calibrated | 67.3% | 4.2% | 88.3% | 0.406 | 4.4k | 14.8 s |
| + verification by the large model, calibrated | 65.5% | 4.9% | **98.8%** | 0.371 | 7.2k | 35.7 s |

What the numbers say:

- **Scope filtering is the biggest retrieval lever**: evidence in the top 5 goes from 29% (BM25 on fixed chunks) to **77%** (section chunks with context headers, hybrid, rerank, company/year filter); without the filter the best configuration reaches 66%.
- **Verification buys traceability, not accuracy.** With the large auditor, 98.8% of the claims a user sees trace to a verbatim quote with matching figures, against 86.5% for the strongest unverified pipeline: +6.0 to +18.9 points in a paired bootstrap, the only difference between pipelines whose interval excludes zero. On this question set it costs ~3× the tokens and does not raise utility (every utility gap is within noise), so the learned router sends numeric questions to `naive` and narrative ones to `hybrid_rerank`, and keeps verification for when an audit trail is the requirement.
- **Unanswerable questions**: every pipeline abstained on all 30, including the 12 false-premise traps where retrieval does return revenue passages a careless model could quote. Abstention held on every one; a harder test would need premises closer to what the filing does say (see Limitations).
- **Temporal diff** on synthetic edits with known ground truth: new / removed paragraphs at 96.7% precision and 100% recall, modified paragraphs at 100% precision and 90.6% recall.

Two fixes came out of reading the errors rather than the averages (measured on the first 131 questions); both are covered by regression tests and reported with before/after numbers:

| fix | found by | effect |
|---|---|---|
| The auditor rejected correct claims (`"S3"` source labels, bare table-cell quotes, `[...]` elisions) | Tracing every question the unverified pipeline got right and the verified one abstained on | `verified` accuracy 54.9% → 64.6% before calibration; faithfulness numbers of every pipeline now measured with the fixed auditor |
| "Net income" answered with the consolidated line (incl. noncontrolling interests) | 27 of 32 wrong numeric answers were this one definitional mismatch, each figure verbatim in the filing | One analyst convention added to the prompt for net-income questions (EPS line). Wrong net-income answers across the four pipelines 27 → 6. Added after error analysis on this same set, so read it as a fixed bug, not as held-out performance |

Full report with every ablation row, bootstrap confidence intervals, the Pareto frontier and the risk-coverage curve: [`reports/EVAL_REPORT.md`](reports/EVAL_REPORT.md) (regenerate with `python -m diligence_rag report`).

<p align="center"><img src="reports/pareto.png" width="48%"> <img src="reports/risk_coverage.png" width="48%"></p>

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-dev.txt
cp .env.example .env                                # set SEC_CONTACT and GEMINI_API_KEY

python -m diligence_rag fetch            # 10-Ks + XBRL facts from SEC EDGAR (cached)
python -m diligence_rag build            # chunk + embed: fixed / section / section_ctx indexes
python -m diligence_rag golden           # golden set (XBRL figures, verified-absent questions, narrative)
python -m diligence_rag retrieval-eval   # retrieval ablation grid, no LLM calls
python -m diligence_rag eval             # end-to-end grid (resumable, cached)
python -m diligence_rag calibrate        # abstention policy + cost router
python -m diligence_rag temporal-eval    # synthetic + real diff evaluation
python -m diligence_rag report           # reports/EVAL_REPORT.md + charts

python -m diligence_rag ask "How does Boeing describe its supply chain risks?"
python -m diligence_rag diff NVDA 2024 2025
streamlit run app.py
```

Example (real output):

```text
$ python -m diligence_rag ask "How much net income did NVIDIA report for fiscal year 2025?" --config verified
[pipeline: verified | route: qa | confidence 0.89]

For fiscal year 2025, NVIDIA reported net income of $72,880 million. [S3]

Evidence (verbatim, checked against the cited source):
  [S3] "Net income | $ | 72,880"

Sources: [S1] NVDA-2025-7-0018, [S2] NVDA-2025-7-0017, [S3] NVDA-2025-7-0007, ...
```

Tests run offline (fake LLM, hashing embedder, synthetic filings): `pytest --cov=diligence_rag` (83 tests, coverage gate 80% in CI).

## Design decisions and trade-offs

- **Check the checker.** An LLM verifier can hallucinate too, so its output is never trusted alone: the quote must exist in the source and the figures must match deterministically. This costs one extra LLM call per answer, and the eval measures whether it pays for itself: it does for traceability (faithfulness 86.5% → 98.8% with the large auditor), not for raw utility on this question set, so the learned router does not pick it on this set; it stays available as a preset (`--config verified_large`) when an audit trail is the requirement.
- **Abstention is a business parameter.** The -3 penalty encodes "a wrong figure is three times worse than a gap". A different client can change it and re-calibrate in seconds.
- **Ground truth not written by an LLM where possible.** Figures come from XBRL; abstentions are graded deterministically. Only narrative answers use an LLM judge, and those results are labelled as such.
- **Paragraph-level diff instead of asking the LLM "what changed"**: an LLM comparing two 30-page sections misses and invents changes; alignment is exhaustive and cheap, and the LLM only writes the summary.

## Real-data issues found (and how they are handled)

Synthetic tests passed long before the real corpus did. Running on actual EDGAR data surfaced:

| Issue | Example | Handling |
|---|---|---|
| Heavy filers push old 10-Ks out of the "recent" submissions block | JPM files ~25k prospectuses a year; only 1 of 3 10-Ks was visible | Page through the paginated submission history until N 10-Ks are found |
| Ticker remapped to a new legal entity | `XOM` now maps to ExxonMobil Holdings Corp, which has no 10-K yet | Explicit, commented CIK override to the issuer that holds the filing history (and its XBRL facts) |
| Running page headers repeat "Item 1A" on every page | MSFT sections were cut into page-sized fragments | Consecutive headings for the same item are merged and dropped from the body |
| Item 7 only says "Reference is made to the section entitled MD&A" | JPM, XOM | Recover the section by its annual-report heading; reject spans that contain Item headings (table of contents) |
| The verifier was rejecting **correct** answers (found by tracing every case where the unverified pipeline was right and the verified one abstained) | The auditor model echoes the prompt's labels (`"sources": ["S3"]`), quotes a bare table cell (`"3,219"`), or elides with `[...]` | Accept `S3`/`[S3]` labels; allow short quotes only when they are a figure matched as a whole token; check each side of an elision. 13 of 16 lost answers recovered, and the strict checks still reject paraphrased quotes and the European-decimal `$62,6 billion` |

## Limitations

- Financial statement tables (Item 8) are not indexed; figures only stated there are out of scope (and excluded from the golden set rather than counted as failures).
- Narrative grading relies on an LLM judge; spot-check `data/eval/results.jsonl`.
- 143 questions and one run per pipeline: the report's paired bootstrap shows every utility gap between pipelines is within noise; only the faithfulness gain of large-model verification is clearly real.
- Unanswerable questions, false premises included, turned out easy for every pipeline; premises that partially match the filing (a segment that exists but for a different year, a metric reported only as a range) would test abstention harder.
- Section splitting uses "Item N." headings plus a heading-based fallback for a cross-referenced MD&A; other non-standard layouts fall back to the whole document.
- The SEC data is public; nothing here is investment advice.
