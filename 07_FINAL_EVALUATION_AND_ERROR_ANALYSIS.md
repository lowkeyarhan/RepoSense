# Step 07: Final Evaluation and Error Analysis

## Goal

Perform a final, unbiased evaluation of selected models and understand their strengths and failure modes.

## Prerequisites

- Preprocessing pipeline frozen.
- Model selection completed using validation data.
- Final model checkpoints and baseline artifacts saved.
- No further tuning decisions depend on test results.

## Test-set rule

Use the supplied official test split only for final evaluation. Do not use it to tune hyperparameters, prompts, thresholds, class weights, preprocessing, or model selection.

If compute limits require a sample for a prompted model, document the sample size, seed, and selection method. Keep that result clearly separate from full-test results.

## Tasks

### 1. Reload final artifacts

Load each selected model from disk. Do not retrain during the final evaluation script.

### 2. Generate predictions

For every evaluated test example, save:

- Issue ID if available (not as model input)
- True label
- Predicted label
- Optional confidence/logits where meaningful
- Model identifier and run ID

### 3. Calculate metrics

Primary:

- Macro-F1

Also:

- Per-class precision, recall and F1
- Accuracy
- Weighted-F1
- Confusion matrix

Include class support counts. Use a fixed class order for every report and plot.

### 4. Compare models fairly

Create a comparison table that records:

- Model
- Training data size
- Evaluation data size
- Macro-F1
- Weighted-F1
- Accuracy
- Runtime/latency if measured
- Notes on sampling or hardware

Do not compare full-test results with a sampled validation result as though they were equivalent. Do not directly compare official NLBSE Micro-F1 values with RepoSense Macro-F1.

### 5. Error analysis

Inspect representative false positives and false negatives for each class. Look for:

- Confusion between Bug and Feature / Enhancement
- Questions phrased as bug reports
- Documentation issues that resemble feature requests
- Very short or ambiguous issue text
- Missing or extremely long descriptions

Describe patterns without exposing unnecessary personal information from issue authors.

### 6. Create plots and report

Save:

- Confusion matrix per selected model
- Per-class F1 comparison
- Optional precision-recall or confidence analysis if appropriate

Write `results/final_evaluation.md`.

## Deliverables

- `src/evaluate.py`
- Test predictions under `results/predictions/`
- Metrics JSON/CSV under `results/metrics/`
- Plots under `results/plots/`
- Final evaluation report and model comparison table

## Acceptance checks

- Test split is used only after model selection is complete.
- Metrics are computed from saved predictions with a fixed label order.
- Evaluation sample sizes are explicit.
- Results are reproducible from saved model artifacts and documented commands.
