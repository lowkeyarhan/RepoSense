# RepoSense: Project Overview and Master Handoff

## Purpose

RepoSense is an AI-powered GitHub Issue Triage Assistant. Given an issue title and description, it predicts one of four categories:

1. Bug
2. Feature / Enhancement
3. Question
4. Documentation

The primary model is **DistilBERT fine-tuned for four-class classification**. The project also compares it with simpler and prompted baselines.

## Dataset

Use the NLBSE'23 issue report classification dataset.

- Training archive: `https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz`
- Test archive: `https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-test.csv.tar.gz`
- Extracted filenames:
  - `nlbse23-issue-classification-train.csv`
  - `nlbse23-issue-classification-test.csv`
- Approximate total: 1.4 million English-language GitHub issues.
- Supplied split: 1,275,881 training rows and 142,320 test rows.
- Expected columns include issue ID, labels, title, body, and author_association. Inspect the actual CSV headers before relying on exact names.

The official repository contains notebooks describing dataset construction and FastText/RoBERTa baselines:
`https://github.com/nlbse2023/issue-report-classification`

**Important:** The official `1-Dataset.ipynb` notebook reconstructs the dataset using BigQuery. Do not run it to obtain the CSVs; download the already-extracted dataset archives from the links above instead.

## Evaluation principles

- Primary metric: **Macro-F1**, because the classes are imbalanced.
- Also report per-class precision, recall and F1, accuracy, weighted-F1, and a confusion matrix.
- Keep the official test set separate and untouched until final evaluation.
- Create validation data from the training split only.
- Do not compare scores from different test subsets as if they were directly comparable.
- The proposal's target is Macro-F1 >= 0.70. Treat this as a project target, not a guaranteed outcome.
- The official competition README reports Micro-F1 for its baselines; those numbers are not directly comparable to our Macro-F1 results.

### Prompted baselines (Step 05)
Prompted LLMs run **locally** on the target machine (decided 2026-12-18):
MiMo-V2.6-Distill-Qwen-9B (`mimo-v2.6:latest`, 8.7GB) + Ornith-1.5-9B (`ornith-1.5:9b`, 6.6GB), both via Ollama smallest tags, run sequentially on 16GB.
Cloud/NIM hosted models were evaluated and rejected (Gemma function-not-provisioned
for the API key; Laguna-XS-2.1 33B/20GB and MiniMax-M3.1-Flash 428B exceed 16GB local
memory; Qwen4 reasoning model showed empty outputs and 429 throttling).
LLM results are measured on a fixed validation sample and compared only against
classical models scored on those identical sample ids (see Step 05 handoff).

## Hardware and environment

Target machine: MacBook Pro M2 Pro, 16 GB unified memory.

- Use Python 3.11 in a virtual environment.
- PyTorch can use Apple's MPS backend where supported.
- Start with a stratified 20k–50k training subset for pipeline debugging and initial experiments.
- Scale up only after the pipeline is stable.
- Run large experiments sequentially, not simultaneously.
- Monitor memory use and keep sufficient free disk space.
- If an operation is unsupported on MPS, use a documented CPU fallback.

## Expected repository layout

```text
RepoSense/
├── references/issue-report-classification/   # official reference repository
├── data/
│   ├── raw/                       # downloaded, unchanged CSVs
│   └── processed/                 # cleaned/split data or manifests
├── notebooks/                     # exploration and experiments
├── src/                            # reusable Python modules/scripts
├── models/                          # saved trained model artifacts
├── app/                             # Streamlit interface
├── results/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── requirements.txt
└── README.md
```

## Ground rules for every coding agent

Whether using GPT-6 or OpenCode:

1. Read this file and the specific task handoff before changing code.
2. Inspect the current repository before creating or overwriting files.
3. Do not invent dataset columns, label values, or file paths. Inspect them.
4. Do not modify raw data.
5. Do not leak test-set information into training, preprocessing decisions, or tuning.
6. Use deterministic seeds where practical and record them.
7. Prefer small, testable functions over one giant notebook.
8. Do not silently change the four-class task or label definitions.
9. Add tests or sanity checks for data transformations and predictions.
10. Update the project README and experiment notes when behavior changes.

## Suggested order

1. Environment and data acquisition
2. Dataset exploration
3. Cleaning and split preparation
4. Classical ML baselines
5. Prompted LLM baselines
6. DistilBERT fine-tuning
7. Final evaluation and error analysis
8. Prediction pipeline and Streamlit app
9. Documentation and reproducibility

## Definition of done

The project is complete when a user can enter a GitHub issue title and description, receive one of the four categories, and the team can reproduce the reported evaluation results from documented commands and saved configurations.
