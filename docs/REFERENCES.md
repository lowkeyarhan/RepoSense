# Reference Repository Guide

## 1. Purpose of This Folder

The folder `references/issue-report-classification/` contains the official NLBSE'23 Issue Report Classification repository.

It is included inside RepoSense as a **reference repository**.

We use it to understand:

- How the original NLBSE'23 dataset was constructed.
- How the official baseline models were implemented.
- How the original researchers approached issue classification.
- How to compare our experimental results with existing implementations.

**Important:** This folder is not our main project implementation. Do not develop RepoSense inside it.

---

## 2. Important Files and Their Purpose

The following notebooks are particularly relevant:

### `1-Dataset.ipynb`

Purpose:

- Explains how the original NLBSE'23 dataset was collected and prepared.
- Uses GitHub data from Google BigQuery.
- Includes language identification and dataset construction steps.

How we use it:

- Study it to understand the dataset's origin and preparation methodology.
- Refer to it when documenting the dataset in our project report.

Do not execute it to download or recreate the dataset.

We already use the official pre-generated CSV archives, so running this notebook is unnecessary and may require BigQuery access and additional costs.

### `2-Template-fastText.ipynb`

Purpose:

- Contains the official FastText baseline implementation.

How we use it:

- Study its preprocessing and training methodology.
- Understand how FastText approaches issue classification.
- Use it as a reference when implementing or comparing our own classical baselines.

Do not blindly copy the notebook into our implementation.

### `3-Template-RoBERTa.ipynb`

Purpose:

- Contains the official RoBERTa baseline implementation.

How we use it:

- Study its model setup and fine-tuning approach.
- Understand the original transformer-based baseline.
- Refer to it when comparing our DistilBERT approach with an existing transformer model.

Do not replace our planned primary model with RoBERTa without an explicit project decision.

---

## 3. Where Our Actual Dataset Comes From

RepoSense uses the official pre-generated NLBSE'23 CSV archives.

Training dataset:

`nlbse23-issue-classification-train.csv`

Test dataset:

`nlbse23-issue-classification-test.csv`

These files are downloaded from the official dataset hosting location:

- Training: https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz
- Test: https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-test.csv.tar.gz

The archives are extracted and stored in:

```text
data/
└── raw/
    ├── nlbse23-issue-classification-train.csv
    └── nlbse23-issue-classification-test.csv
```

These CSV files are our actual source data for training, validation and testing.

**Important distinction:**

- The reference repository contains notebooks and original implementations.
- The CSV archives contain the actual dataset used by RepoSense.
- Both relate to the same NLBSE'23 dataset.

We do not need to recreate the dataset using BigQuery.

---

## 4. How the Reference Repository Fits into Our Workflow

Use the reference repository at the appropriate stages:

| Project stage         | Reference material           | Purpose                         |
| --------------------- | ---------------------------- | ------------------------------- |
| Dataset understanding | `1-Dataset.ipynb`            | Understand dataset construction |
| Baseline research     | `2-Template-fastText.ipynb`  | Study FastText                  |
| Transformer research  | `3-Template-RoBERTa.ipynb`   | Study RoBERTa                   |
| Dataset documentation | Official dataset methodology | Describe the dataset accurately |
| Model comparison      | Official baseline results    | Provide research context        |

The reference repository is primarily for understanding and comparison.

Our actual experiments, preprocessing, training and evaluation must happen inside the RepoSense project structure.

---

## 5. Where Our Own Code Must Go

All new RepoSense implementation must remain outside `references/issue-report-classification/`.

Use this project structure:

```text
RepoSense/
│
├── references/issue-report-classification/   # Official reference repository
│
├── data/
│   ├── raw/                       # Original CSV files
│   └── processed/                 # Cleaned and split datasets
│
├── notebooks/                     # Our own experiment notebooks
│
├── src/                            # Our actual implementation
│
├── models/                         # Trained model artifacts
│
├── app/                            # RepoSense application
│
├── results/                        # Metrics, plots and reports
│
├── tests/                          # Project tests
│
├── README.md
├── requirements.txt
└── REFERENCE_REPOSITORY_GUIDE.md
```

Do not move our own implementation into the reference repository.

---

## 6. Instructions for GPT-6 and OpenCode

Whenever working on RepoSense:

1. Treat `references/issue-report-classification/` as an upstream reference repository.
2. Inspect its notebooks when relevant to the current task.
3. Use its implementations to understand established baseline approaches.
4. Do not modify its original notebooks or source files unless explicitly instructed.
5. Do not run `1-Dataset.ipynb` to recreate the dataset.
6. Do not download or recreate duplicate copies of the dataset unnecessarily.
7. Implement all new project code inside RepoSense's own `src/`, `notebooks/`, `tests/`, `app/` and other designated directories.
8. Clearly distinguish our experimental results from results reported by the original NLBSE'23 repository.
9. Do not claim that we implemented or trained a model simply because its notebook exists in the reference folder.
10. Preserve the reference repository for future research and comparison.

If an official implementation is useful, study its methodology and implement an appropriate version within RepoSense rather than modifying the reference repository.

---

## 7. Final Rule

**The reference repository teaches us how the original research was conducted. Our RepoSense codebase is where we conduct our own research and build our system.**

Keep these two purposes separate throughout the project.
