# LLM Baseline Comparison — scores generated so far

Generated: 2026-12-18 23:01 · **STATUS: IN PROGRESS** (MiMo generation still running)

Fixed sample: balanced validation, 100/class (n=400), seed 42 (`llm_sample_100perclass_seed42.json`).
MiMo completed: **237/400** — completed-subset label counts: {'bug': 100, 'feature': 100, 'question': 37}.
Sample order is label-sorted, so the completed subset is **not** label-balanced yet; use the aligned-subset table for fair so-far comparison.

## Same-sample scores — classical on full 400 (complete)

| model | n | Macro-F1 | Weighted-F1 | Accuracy | Invalid |
|---|---|---|---|---|---|
| dummy | 400 | 0.1000 | 0.1000 | 0.2500 | 0 |
| tfidf_logreg | 400 | 0.7708 | 0.7708 | 0.7725 | 0 |
| tfidf_linearsvc | 400 | 0.7459 | 0.7459 | 0.7500 | 0 |

## Aligned subset — classical vs MiMo on MiMo-completed ids only

| model | n | Macro-F1 | Weighted-F1 | Accuracy | Invalid |
|---|---|---|---|---|---|
| dummy | 237 | 0.1978 | 0.2504 | 0.4219 | 0 |
| tfidf_logreg | 237 | 0.6403 | 0.8723 | 0.8608 | 0 |
| tfidf_linearsvc | 237 | 0.6454 | 0.8766 | 0.8692 | 0 |
| mimo-v2.6:latest (local Ollama) | 237 | 0.4992 | 0.8590 | 0.8439 | 5 |

MiMo latency on completed records: mean 15.02s, p95 26.95s, max 59.71s.

## Per-class F1 (aligned subset)

| model | bug | feature | question | documentation |
|---|---|---|---|---|
| dummy | 0.5935 | 0.0000 | 0.0000 | 0.0000 |
| tfidf_logreg | 0.8768 | 0.9005 | 0.7838 | 0.0000 |
| tfidf_linearsvc | 0.8962 | 0.8854 | 0.8000 | 0.0000 |
| mimo-v2.6:latest | 0.8657 | 0.9000 | 0.7302 | 0.0000 |

## Context only — Step 04 full validation (121,148 rows, different denominator: do not compare directly)

| model | Macro-F1 | Accuracy |
|---|---|---|
| dummy | 0.1733 | 0.5306 |
| logreg | 0.7037 | 0.8199 |
| linearsvc | 0.7220 | 0.8420 |

Sources: `results/predictions/classical_*.jsonl` (400 each, complete), `llm_mimo_v2_6_latest_100perclass_seed42.jsonl` (partial, checkpointed).
Ornith-1.5-9B: not yet installed/generated — absent from this snapshot. Invalid LLM parses count as errors.
This file is an interim snapshot; the final Step-05 comparison will be regenerated at 400/400 per LLM.
