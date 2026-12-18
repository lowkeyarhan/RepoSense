# RepoSense

AI-powered GitHub Issue Triage Assistant: given an issue title and description,
predict one of Bug / Feature / Question / Documentation. Primary model is a
fine-tuned DistilBERT. See `docs/PROJECT_OVERVIEW.md` for the full handoff.

## Setup (Step 01 — verified 2026-12-15)

Target: macOS Apple Silicon, Python 3.11.

```bash
# Python 3.11 via uv (already installed on this machine); alternatively use
# python3.11 from Homebrew/pyenv if present.
uv python install 3.11
uv venv --seed --python 3.11 .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Equivalent without uv, if `python3.11` is on PATH:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` is a full `pip freeze` of the working `.venv` (167 pinned
packages), so the commands above reproduce this exact environment.

## Environment variables

```bash
cp .env.example .env   # then set NVIDIA_API_KEY=nvapi-... in .env (git-ignored)
```

Configurable in `.env` (loaded by `reposense/config.py`, real env vars win).
Providers are per-model (`ollama` | `transformers` | `nim`): `LLM_PROVIDER_A` / `LLM_PROVIDER_B`,
`LLM_MODEL_A` / `LLM_MODEL_B` (Step 05 local pair: MiMo-V2.6-9B + Ornith-1.5-9B via Ollama),
`OLLAMA_BASE_URL`, `LLM_DEVICE`, and for hosted NIM only `LLM_API_KEY` / `LLM_BASE_URL`
(`NVIDIA_*` legacy aliases also work), `LLM_TEMPERATURE`,
`LLM_MAX_TOKENS`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`, `LLM_MIN_INTERVAL_S`,
`LLM_SAMPLE_PER_CLASS`, `LLM_SAMPLE_SEED`, `LLM_BODY_MAX_CHARS`.

## Verify

```bash
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
ls -lh data/raw/
```

Verified on this machine: Python 3.11.18, torch 2.15.0, MPS built and
available (tensor test passed). Key versions: transformers 5.27.1,
datasets 5.2.0, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6, streamlit 1.68.0.

## Data

Official NLBSE'23 dataset, downloaded from the archive URLs in
`docs/PROJECT_OVERVIEW.md` (do **not** run `1-Dataset.ipynb` in the reference
repo — it queries BigQuery):

- `data/raw/nlbse23-issue-classification-train.csv` — 1,275,881 rows
- `data/raw/nlbse23-issue-classification-test.csv` — 142,320 rows
- Columns (both files): `id, labels, title, body, author_association`

**Never edit the raw CSVs.** Cleaned/split data goes in `data/processed/`:

```bash
PYTHONPATH=src python -m reposense.data.preprocessing                                    # rebuild processed Parquet artifacts (seed 42)
python -m unittest discover -s tests -v                        # preprocessing unit tests
```

Processed artifacts (git-ignored): `train_clean.parquet` (1,090,323 rows),
`validation.parquet` (121,148), `test_clean.parquet` (142,320, official split
preserved), `sample_train_20k.parquet`. Load via `reposense/data/data_loader.py`.
Decisions/policy: `outputs/cleaning_decisions.md`.
The reference repo in `references/issue-report-classification/` is upstream code, not
RepoSense source — RepoSense code lives in `src/`.

## Layout

```text
docs/                  project docs + step handoffs (start: docs/DEVELOPMENT_ROADMAP.md)
src/reposense/         data/ (preprocessing, loader, profile) · models/ (classical, llm, distilbert)
                       evaluation/ (metrics, comparison, report) · inference/ · config.py
data/raw/              unchanged downloaded CSVs
data/processed/        Parquet artifacts (git-ignored; rebuild: PYTHONPATH=src python -m reposense.data.preprocessing)
notebooks/             01 exploration · 02 preprocessing · 03 classical · 04 llm (05 distilbert in Step 06)
artifacts/models/      classical/ (joblib) · llm/ · distilbert/
outputs/               metrics/ · plots/ · predictions/ (+ dataset_profile/cleaning_decisions reports)
app/                   Streamlit app (Step 08)
references/            official NLBSE'23 reference repo (upstream, not RepoSense code)
tests/                 unit tests (PYTHONPATH=src via test sys.path)
```

## Step 01 verification (2026-12-15)

- Imports OK in a fresh activated shell; MPS built/available, tensor test passed.
- Train CSV: 1,275,881 rows, sha256 `1a914b8c737e6067c452f56aec6e03a87b347159ba797cf677db17a2eb75ee24`
- Test CSV: 142,320 rows, sha256 `97baf4adbb5ed834aebf0fd2cb5ac565f98eda68e54b1125ab635d9d225b68a4`
- Raw CSVs are git-ignored (too large for GitHub) and must never be edited.
