# Step 01: Environment Setup and Dataset Acquisition

## Goal

Set up a reproducible Python environment, clone the official NLBSE'23 reference repository, and download the supplied train/test CSV archives.

## Read first

- `docs/PROJECT_OVERVIEW.md`
- Inspect the current repository and preserve existing work.

## Target environment

- macOS on Apple Silicon (M2 Pro, 16 GB unified memory)
- Python 3.11
- Git
- VS Code or another editor
- Jupyter
- PyTorch with MPS support where available

## Tasks

### 1. Create the project folders

Create the agreed RepoSense structure. Do not create fake placeholder model files or datasets.

### 2. Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install dependencies

Install only what is needed initially:

```bash
pip install torch torchvision torchaudio
pip install transformers datasets accelerate
pip install scikit-learn pandas numpy pyarrow
pip install evaluate matplotlib seaborn
pip install jupyter ipykernel
pip install streamlit
```

Add optional packages such as `setfit`, `sentence-transformers`, or an Ollama client only when the relevant experiment is actually being implemented.

### 4. Clone the official reference repository

From the RepoSense root:

```bash
git clone https://github.com/nlbse2023/issue-report-classification.git
```

If it already exists, inspect it rather than cloning again.

### 5. Download the supplied dataset archives

```bash
mkdir -p data/raw
curl -L "https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz" -o data/raw/train.tar.gz
curl -L "https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-test.csv.tar.gz" -o data/raw/test.tar.gz
tar -xzf data/raw/train.tar.gz -C data/raw
tar -xzf data/raw/test.tar.gz -C data/raw
```

Expected extracted files:

- `data/raw/nlbse23-issue-classification-train.csv`
- `data/raw/nlbse23-issue-classification-test.csv`

Keep the archives unless disk space requires removing them after verifying the extracted files. Never edit the raw CSVs.

### 6. Verify the environment and data

- Print Python and package versions.
- Check that both CSV files exist and are non-empty.
- Read only a small sample first.
- Print headers, row counts, and a few records.
- Check MPS availability:

```python
import torch
print(torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
```

## Deliverables

- Working `.venv`
- `requirements.txt` with pinned or documented package versions
- Official reference repository cloned
- Both raw CSVs downloaded and verified
- A short setup section in the root README

## Acceptance checks

- A fresh terminal can activate `.venv`.
- Imports for required libraries work.
- Both raw CSVs can be opened.
- The raw data files have not been modified.
- The official reference repo is not confused with the RepoSense source code.

## Constraints

Do not run `1-Dataset.ipynb` to recreate the dataset. That notebook queries BigQuery; use the provided archives instead.
