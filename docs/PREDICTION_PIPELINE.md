# Step 08: Prediction Pipeline and Streamlit Application

## Goal

Build a usable interface that accepts a GitHub issue title and description and displays RepoSense's predicted category.

## Prerequisites

- A selected, saved model checkpoint.
- Shared label mapping.
- Preprocessing/input formatting frozen.
- A reliable inference function.

## Architecture

The UI should not contain training code.

Recommended flow:
`app/app.py` → `src/predict.py` → saved model/tokenizer → predicted label → UI result.

## Tasks

### 1. Implement `src/predict.py`

Provide a clean function, for example:
`predict_issue(title: str, body: str) -> prediction_result`

It should:

- Validate inputs.
- Apply the exact training-time title/body formatting.
- Tokenize using the saved tokenizer.
- Load/use the saved model.
- Run inference mode without gradients.
- Map the predicted class ID to the class name.
- Return a structured result.

Only show confidence if it is computed and interpreted responsibly. A softmax score is not automatically a calibrated probability.

### 2. Avoid reloading the model for every click

Use Streamlit resource caching or an equivalent pattern so the model is loaded once per app process.

### 3. Build `app/app.py`

Include:

- RepoSense title and short explanation.
- Issue title input.
- Issue description text area.
- Predict button.
- Predicted category.
- Optional model/version information.
- Clear validation and error messages.

### 4. Build `app/components.py`

Keep reusable display components here if the UI becomes large. Do not create unnecessary abstraction for a tiny app.

### 5. Test cases

Test:

- Normal issue with title and body.
- Empty title.
- Empty body.
- Both fields empty.
- Very long issue body.
- Technical text containing code, punctuation, and stack traces.
- One example from each category, where available.

### 6. Run

From the project root:

```bash
streamlit run app/app.py
```

## Deliverables

- `src/predict.py`
- `app/app.py`
- Optional `app/components.py`
- Inference tests
- README usage instructions

## Acceptance checks

- App starts from a documented command.
- Input uses the same formatting as training.
- Model loads successfully from the saved artifact path.
- Prediction is one of the four allowed labels.
- Empty and malformed inputs are handled.
- No training or test-set evaluation is triggered by the UI.
