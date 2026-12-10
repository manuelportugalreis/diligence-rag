# DiligenceRAG evaluation report

Generated 2026-12-10. Small model: `gemini-3.5-flash-lite`, large model (also judge/auditor): `gemma-4-26b-a4b-it`.

## Golden set

| type | ground truth from | n |
|---|---|---|
| narrative | llm | 30 |
| numeric | xbrl | 83 |
| unanswerable | template | 30 |

## Retrieval ablation (no LLM involved)

![retrieval](retrieval.png)

| chunking | mode | rerank | scope_filter | hit@1 | hit@5 | mrr@10 |
|---|---|---|---|---|---|---|
| section_ctx | hybrid | yes | yes | 0.363 | 0.770 | 0.533 |
| section_ctx | dense | no | yes | 0.407 | 0.761 | 0.553 |
| section_ctx | dense | yes | yes | 0.363 | 0.761 | 0.530 |
| section_ctx | bm25 | yes | yes | 0.372 | 0.761 | 0.529 |
| section | dense | yes | yes | 0.372 | 0.743 | 0.524 |
| fixed | dense | yes | yes | 0.425 | 0.735 | 0.546 |
| section_ctx | hybrid | no | yes | 0.372 | 0.735 | 0.522 |
| section | hybrid | yes | yes | 0.372 | 0.735 | 0.520 |
| fixed | hybrid | yes | yes | 0.425 | 0.717 | 0.546 |
| section | bm25 | yes | yes | 0.372 | 0.717 | 0.517 |
| fixed | bm25 | yes | yes | 0.425 | 0.708 | 0.543 |
| section | dense | no | yes | 0.363 | 0.708 | 0.511 |
| section | hybrid | no | yes | 0.354 | 0.690 | 0.495 |
| section_ctx | dense | no | no | 0.354 | 0.664 | 0.485 |
| fixed | dense | no | yes | 0.292 | 0.655 | 0.442 |
| section_ctx | hybrid | no | no | 0.283 | 0.637 | 0.426 |
| fixed | hybrid | no | yes | 0.257 | 0.628 | 0.409 |
| section_ctx | dense | yes | no | 0.257 | 0.602 | 0.404 |
| section_ctx | hybrid | yes | no | 0.248 | 0.593 | 0.402 |
| section_ctx | bm25 | no | yes | 0.248 | 0.584 | 0.390 |
| section_ctx | bm25 | yes | no | 0.265 | 0.575 | 0.397 |
| section | bm25 | no | yes | 0.248 | 0.575 | 0.369 |
| fixed | bm25 | no | yes | 0.230 | 0.504 | 0.347 |
| section | dense | no | no | 0.248 | 0.496 | 0.347 |
| fixed | hybrid | yes | no | 0.150 | 0.496 | 0.289 |
| fixed | dense | no | no | 0.159 | 0.469 | 0.283 |
| fixed | dense | yes | no | 0.150 | 0.460 | 0.270 |
| section | hybrid | no | no | 0.212 | 0.442 | 0.317 |
| section | dense | yes | no | 0.168 | 0.442 | 0.282 |
| section | hybrid | yes | no | 0.168 | 0.442 | 0.279 |
| fixed | bm25 | yes | no | 0.177 | 0.434 | 0.266 |
| section | bm25 | yes | no | 0.150 | 0.407 | 0.244 |
| fixed | hybrid | no | no | 0.124 | 0.398 | 0.234 |
| section_ctx | bm25 | no | no | 0.142 | 0.372 | 0.230 |
| section | bm25 | no | no | 0.168 | 0.310 | 0.234 |
| fixed | bm25 | no | no | 0.124 | 0.292 | 0.200 |

## End-to-end results

Before calibration (default gate: answer if at least half the claims verify):

| config | n | accuracy_answerable | abstain_rate_unanswerable | wrong_answer_rate | selective_accuracy | faithfulness | utility_per_q | tokens_per_q | latency_p50_s |
|---|---|---|---|---|---|---|---|---|---|
| naive | 143 | 0.611 | 1.000 | 0.028 | 0.945 | 0.898 | 0.399 | 2,622 | 1.109 |
| hybrid_rerank | 143 | 0.735 | 1.000 | 0.042 | 0.933 | 0.865 | 0.455 | 2,640 | 10.2 |
| verified | 143 | 0.681 | 1.000 | 0.049 | 0.917 | 0.886 | 0.392 | 4,417 | 14.8 |
| verified_large | 143 | 0.664 | 1.000 | 0.049 | 0.915 | 0.988 | 0.378 | 7,208 | 35.7 |

After calibrated abstention (out-of-fold decisions, so no question is judged by a policy fit on it):

| config | n | accuracy_answerable | abstain_rate_unanswerable | wrong_answer_rate | selective_accuracy | faithfulness | utility_per_q | tokens_per_q | latency_p50_s |
|---|---|---|---|---|---|---|---|---|---|
| naive | 143 | 0.611 | 1.000 | 0.028 | 0.945 | 0.898 | 0.399 | 2,622 | 1.109 |
| hybrid_rerank | 143 | 0.735 | 1.000 | 0.042 | 0.933 | 0.865 | 0.455 | 2,640 | 10.2 |
| verified | 143 | 0.673 | 1.000 | 0.042 | 0.927 | 0.883 | 0.406 | 4,417 | 14.8 |
| verified_large | 143 | 0.655 | 1.000 | 0.049 | 0.914 | 0.988 | 0.371 | 7,208 | 35.7 |

USD columns appear only when `PRICE_<model>` is set in `.env`; prices are never guessed.

### How much of this is noise?

Paired bootstrap over questions (1,000 resamples, every pipeline scored on the same resample), calibrated decisions. `*` marks a difference whose 95% interval excludes zero.

| config | utility / q [95% CI] | Δ utility vs hybrid_rerank [95% CI] | wrong-answer rate [95% CI] | faithfulness [95% CI] | Δ faithfulness vs hybrid_rerank [95% CI] |
|---|---|---|---|---|---|
| naive | 0.399 [0.266, 0.510] | [-0.210, +0.091] | 2.8% [0.7%, 5.6%] | 89.8% [82.5%, 95.5%] | [-0.046, +0.108] |
| hybrid_rerank | 0.455 [0.308, 0.581] | reference | 4.2% [1.4%, 7.7%] | 86.5% [79.2%, 92.8%] | reference |
| verified | 0.406 [0.252, 0.539] | [-0.126, +0.021] | 4.2% [1.4%, 7.7%] | 88.3% [81.1%, 94.7%] | [-0.045, +0.083] |
| verified_large | 0.371 [0.210, 0.503] | [-0.224, +0.042] | 4.9% [1.4%, 9.1%] | 98.8% [95.6%, 100.0%] | [+0.060, +0.189] * |

![pareto](pareto.png)

![risk coverage](risk_coverage.png)

### Router (learned from these results)

```json
{
  "router": {
    "narrative": "hybrid_rerank",
    "numeric": "naive",
    "temporal": "hybrid_rerank"
  },
  "calibration": {
    "verified": {
      "n": 141,
      "threshold": 0.8347785599506328,
      "aurc_in_sample": 0.20046115418535232
    },
    "verified_large": {
      "n": 141,
      "threshold": 0.7562139347580155,
      "aurc_in_sample": 0.21410934864542283
    }
  }
}
```

## Temporal diff (Risk Factors, year over year)

Synthetic edits on 15 real sections (known ground truth):

| new_precision | new_recall | removed_precision | removed_recall | modified_precision | modified_recall |
|---|---|---|---|---|---|
| 0.967 | 1.000 | 0.967 | 1.000 | 1.000 | 0.906 |

Real year-over-year changes detected:

| ticker | from | to | paragraphs_to | unchanged | modified | new | removed |
|---|---|---|---|---|---|---|---|
| AAPL | 2025 | 2026 | 111 | 49 | 39 | 23 | 9 |
| AMZN | 2024 | 2025 | 88 | 68 | 16 | 4 | 4 |
| BA | 2024 | 2025 | 79 | 44 | 29 | 6 | 10 |
| CAT | 2024 | 2025 | 79 | 76 | 3 | 0 | 3 |
| DIS | 2025 | 2026 | 74 | 34 | 30 | 10 | 12 |
| JNJ | 2024 | 2025 | 67 | 57 | 5 | 5 | 1 |
| JPM | 2024 | 2025 | 311 | 71 | 167 | 73 | 115 |
| KO | 2024 | 2025 | 92 | 69 | 16 | 7 | 11 |
| MSFT | 2025 | 2026 | 95 | 49 | 27 | 19 | 3 |
| NKE | 2025 | 2026 | 117 | 76 | 33 | 8 | 12 |
| NVDA | 2025 | 2026 | 176 | 109 | 34 | 33 | 20 |
| PFE | 2024 | 2025 | 82 | 47 | 25 | 10 | 4 |
| TSLA | 2024 | 2025 | 109 | 69 | 28 | 12 | 10 |
| WMT | 2025 | 2026 | 110 | 60 | 39 | 11 | 17 |
| XOM | 2024 | 2025 | 37 | 28 | 9 | 0 | 2 |

## How to read this

- **utility_per_q**: +1 correct answer, -3 wrong answer, 0 abstention (a wrong figure in a diligence memo costs more than a gap).
- **faithfulness**: share of claims in the shown answer that an independent audit (large model + deterministic quote and number checks) could trace to the cited source.
- Narrative answers are graded by an LLM judge; numeric answers and abstentions are graded deterministically against SEC XBRL data.
