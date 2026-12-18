# Experiment Log

| Date | Experiment | Data | Key result | Artifacts |
|---|---|---|---|---|
| 2026-12-15 | Step 01 environment + NLBSE'23 download | Raw train 1,275,881 / test 142,320 | Python 3.11.18, MPS available; row counts + hashes verified | `requirements.txt`, `README.md` |
| 2026-12-15 | Step 02 dataset exploration | Both raw CSVs (streamed) | Labels verified exact vs doc reference; 6,866 train/test ID overlap found | `outputs/dataset_profile.md`, `outputs/plots/` |
| 2026-12-15 | Step 03 cleaning + split | Train → dedup/decontaminate → stratified split | Train 1,090,323 / Val 121,148 / Test 142,320 preserved; seed 42 | `data/processed/*.parquet` (git-ignored), `outputs/cleaning_decisions.md` |
| 2026-12-15 | Step 04 classical baselines | 100k train subset → full validation | SVC Macro-F1 0.7220, LogReg 0.7037, dummy 0.1733 | `artifacts/models/classical/`, `outputs/metrics/baselines_*` |
| 2026-12-18 | Step 05 same-sample classical predictions | Fixed 400 validation sample (100/class, seed 42) | LogReg 0.7708, SVC 0.7459, dummy 0.1000 (Macro-F1 on sample) | `outputs/predictions/classical_*_100perclass_seed42.jsonl` |
| 2026-12-18 | Step 05 MiMo-V2.6 local generation | Same 400 sample, Ollama | In progress (checkpointed JSONL) | `outputs/predictions/llm_mimo_v2_6_latest_100perclass_seed42.jsonl` |
| 2026-12-18 | Step 05 interim comparison snapshot | Aligned completed subset | See `outputs/predictions/LLM_BASELINE_COMPARISON.md` (interim, MiMo partial) | `src/reposense/evaluation/report.py` |
