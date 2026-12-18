# LLM Baseline Comparison

> **Status:** ⏳ IN PROGRESS — interim snapshot · Updated 2026-12-18 23:03

## TL;DR

- Best on the aligned subset: **tfidf_linearsvc** (Macro-F1 0.6461).
- MiMo-V2.6 (local Ollama) generation: **258/400** records so far — 142 remaining.
- Not yet generated: ornith-1.5:9b.

## What data was used?

- Fixed validation sample: **100 issues per class × 4 classes = 400**, seed `42` (balanced).
- Manifest: `llm_sample_100perclass_seed42.json` (exact IDs every model was scored on).
- Aligned subset used below: **258 issues** completed by all present LLMs — counts by true class: bug=100, feature=100, question=58, documentation=0.

> ⚠️ Aligned subset is **not balanced yet** (sample order is label-grouped and generation is in progress). A class with 0 examples in the subset gets F1 = 0 for every model, depressing all Macro-F1 values equally — compare models *within* a table, never across different-n tables.

## Main scores — classical models on the full sample (complete)

| Model | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|
| dummy | 0.1000 | 0.1000 | 0.2500 |
| tfidf_logreg | 0.7708 | 0.7708 | 0.7725 |
| tfidf_linearsvc | 0.7459 | 0.7459 | 0.7500 |

## Main scores — aligned subset (classical vs LLM, same IDs)

| Model | Macro-F1 | Weighted-F1 | Accuracy | Invalid outputs |
|---|---|---|---|---|
| dummy | 0.1862 | 0.2165 | 0.3876 | 0/258 |
| tfidf_logreg | 0.6428 | 0.8646 | 0.8527 | 0/258 |
| tfidf_linearsvc | 0.6461 | 0.8677 | 0.8605 | 0/258 |
| mimo-v2.6:latest | 0.5008 | 0.8476 | 0.8295 | 7/258 |

MiMo latency (completed records): mean 15.64s · p95 28.47s · max 59.71s

## Per-class metrics — aligned subset

| Model | Class | n (true) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| dummy | bug | 100 | 0.3876 | 1.0000 | 0.5587 |
| dummy | feature | 100 | 0.0000 | 0.0000 | 0.0000 |
| dummy | question | 58 | 0.0000 | 0.0000 | 0.0000 |
| dummy | documentation | 0 | 0.0000 | 0.0000 | 0.0000 |
| tfidf_logreg | bug | 100 | 0.8318 | 0.8900 | 0.8599 |
| tfidf_logreg | feature | 100 | 0.9451 | 0.8600 | 0.9005 |
| tfidf_logreg | question | 58 | 0.8491 | 0.7759 | 0.8108 |
| tfidf_logreg | documentation | 0 | 0.0000 | 0.0000 | 0.0000 |
| tfidf_linearsvc | bug | 100 | 0.8120 | 0.9500 | 0.8756 |
| tfidf_linearsvc | feature | 100 | 0.9239 | 0.8500 | 0.8854 |
| tfidf_linearsvc | question | 58 | 0.9545 | 0.7241 | 0.8235 |
| tfidf_linearsvc | documentation | 0 | 0.0000 | 0.0000 | 0.0000 |
| mimo-v2.6:latest | bug | 100 | 0.8286 | 0.8700 | 0.8488 |
| mimo-v2.6:latest | feature | 100 | 0.9000 | 0.9000 | 0.9000 |
| mimo-v2.6:latest | question | 58 | 0.9250 | 0.6379 | 0.7551 |
| mimo-v2.6:latest | documentation | 0 | 0.0000 | 0.0000 | 0.0000 |

## Context only — Step 04 full validation (121,148 rows)

Different denominator (full validation). **Do not compare directly** with the sample tables above.

| Model | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|
| dummy | 0.1733 | 0.3679 | 0.5306 |
| logreg | 0.7037 | 0.8266 | 0.8199 |
| linearsvc | 0.7220 | 0.8411 | 0.8420 |

## Files & reproducibility

- Classical predictions (400 each): `classical_dummy_100perclass_seed42.jsonl`, `classical_tfidf_logreg_…`, `classical_tfidf_linearsvc_…`
- LLM predictions: one `llm_<model>_100perclass_seed42.jsonl` per model, unified 10-field schema, no reasoning field.
- Regenerate this report anytime: `python src/make_comparison_report.py`
- Generate LLM predictions: `python src/llm_baselines.py --only A|B` (checkpointed/resumable per model).
- Invalid LLM parses count as errors (never silently dropped). Models are zero-shot prompted, not fine-tuned.
