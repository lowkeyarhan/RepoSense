# LLM Baseline Comparison

> **Status:** ⏳ IN PROGRESS — interim snapshot · Updated 2026-12-18 23:11

## TL;DR

- Best on the aligned subset: **tfidf_logreg** (Macro-F1 0.7618).
- MiMo-V2.6 (local Ollama) generation: **378/400** records so far — 22 remaining.
- Not yet generated: ornith-1.5:9b.

## What data was used?

- Fixed validation sample: **100 issues per class × 4 classes = 400**, seed `42` (balanced).
- Manifest: `llm_sample_100perclass_seed42.json` (exact IDs every model was scored on).
- Aligned subset used below: **378 issues** completed by all present LLMs — counts by true class: bug=100, feature=100, question=100, documentation=78.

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
| dummy | 0.1046 | 0.1107 | 0.2646 | 0/378 |
| tfidf_logreg | 0.7618 | 0.7639 | 0.7672 | 0/378 |
| tfidf_linearsvc | 0.7406 | 0.7425 | 0.7487 | 0/378 |
| mimo-v2.6:latest | 0.5989 | 0.7498 | 0.7460 | 10/378 |

MiMo latency (completed records): mean 15.85s · p95 31.96s · max 59.71s

## Per-class metrics — aligned subset

| Model | Class | n (true) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| dummy | bug | 100 | 0.2646 | 1.0000 | 0.4184 |
| dummy | feature | 100 | 0.0000 | 0.0000 | 0.0000 |
| dummy | question | 100 | 0.0000 | 0.0000 | 0.0000 |
| dummy | documentation | 78 | 0.0000 | 0.0000 | 0.0000 |
| tfidf_logreg | bug | 100 | 0.7120 | 0.8900 | 0.7911 |
| tfidf_logreg | feature | 100 | 0.7350 | 0.8600 | 0.7926 |
| tfidf_logreg | question | 100 | 0.8354 | 0.6600 | 0.7374 |
| tfidf_logreg | documentation | 78 | 0.8596 | 0.6282 | 0.7259 |
| tfidf_linearsvc | bug | 100 | 0.6643 | 0.9500 | 0.7819 |
| tfidf_linearsvc | feature | 100 | 0.7025 | 0.8500 | 0.7692 |
| tfidf_linearsvc | question | 100 | 0.9194 | 0.5700 | 0.7037 |
| tfidf_linearsvc | documentation | 78 | 0.8846 | 0.5897 | 0.7077 |
| mimo-v2.6:latest | bug | 100 | 0.7131 | 0.8700 | 0.7838 |
| mimo-v2.6:latest | feature | 100 | 0.7143 | 0.9000 | 0.7965 |
| mimo-v2.6:latest | question | 100 | 0.8636 | 0.5700 | 0.6867 |
| mimo-v2.6:latest | documentation | 78 | 0.8889 | 0.6154 | 0.7273 |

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
- Regenerate this report anytime: `PYTHONPATH=src python -m reposense.evaluation.report`
- Generate LLM predictions: `PYTHONPATH=src python -m reposense.models.llm_baselines --only A|B` (checkpointed/resumable per model).
- Invalid LLM parses count as errors (never silently dropped). Models are zero-shot prompted, not fine-tuned.
