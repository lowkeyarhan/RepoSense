# Step 04: Classical Machine-Learning Baselines

## Goal

Establish strong, fast reference models before neural fine-tuning. These baselines help determine whether DistilBERT provides a meaningful improvement.

## Models

Required:

1. Majority-class classifier as a simple sanity check.
2. TF-IDF + Logistic Regression.
3. TF-IDF + Linear SVM.

Optional if time and compute allow:

- FastText baseline, using the official NLBSE notebook as a reference.
- SetFit or another sentence-embedding classifier.

## Data

Use only the training and validation splits created in Step 03. Do not tune on the official test set.

## Tasks

### 1. Establish majority baseline

Predict the most frequent training class for every validation example. Report Macro-F1 and per-class metrics. This is a sanity baseline, not a serious candidate.

### 2. TF-IDF + Logistic Regression

- Use a scikit-learn Pipeline.
- Fit TF-IDF only on training text.
- Consider word n-grams and character n-grams as separate experiments.
- Tune a small, documented set of parameters on validation data.
- Use class weighting only as a deliberate experiment, not an automatic assumption.

### 3. TF-IDF + Linear SVM

- Use `LinearSVC` in a Pipeline.
- Tune only on training/validation.
- Record parameters and any class-weighting experiment.
- If probabilities are required, do not assume LinearSVC directly provides calibrated probabilities. The app can display a predicted class without a confidence score, or use a separately validated calibration approach.

### 4. Evaluate consistently

For each model, report:

- Macro-F1 (primary)
- Per-class precision, recall and F1
- Accuracy
- Weighted-F1
- Confusion matrix
- Training/inference time where measured

### 5. Save artifacts

Save fitted vectorizer and classifier together using a safe, version-compatible format such as `joblib`, under `models/`. Save experiment configuration and metrics under `results/`.

## Mac constraints

Classical sparse models can still consume substantial memory on a large corpus. Start with a stratified subset, measure memory/time, then scale up. Avoid materialising unnecessary dense matrices.

## Deliverables

- `notebooks/03_baseline_experiments.ipynb`
- Reusable training script `reposense/models/classical.py`
- Saved baseline model artifacts
- Metrics JSON/CSV and confusion-matrix plots
- Short comparison table

## Acceptance checks

- Vectorizer is fitted only on training data.
- Validation is used for model selection.
- Test set remains untouched.
- Saved pipeline can reload and predict a new example.
- Every result records data size, seed, and model parameters.
