# Model Training

| Family | Code | Artifacts | Metrics |
|---|---|---|---|
| Classical (dummy, TF-IDF+LogReg, TF-IDF+LinearSVC) | `src/reposense/models/classical.py` | `artifacts/models/classical/*.joblib` | `outputs/metrics/baselines_*.json/csv`, `baseline_comparison.*` |
| Prompted LLMs (local Ollama) | `src/reposense/models/llm_baselines.py` | — (predictions only) | `outputs/predictions/LLM_BASELINE_COMPARISON.md` |
| DistilBERT (Step 06) | `src/reposense/models/train_distilbert.py` (planned) | `artifacts/models/distilbert/` (planned) | — |

Rules (from [00_PROJECT_OVERVIEW.md](00_PROJECT_OVERVIEW.md)): validation from training split only; official test untouched until final evaluation; primary metric Macro-F1; same-sample comparisons must use identical IDs.
