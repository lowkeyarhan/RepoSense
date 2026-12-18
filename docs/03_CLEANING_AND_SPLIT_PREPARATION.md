# Step 03: Text Cleaning and Split Preparation

## Goal

Build a repeatable preprocessing pipeline that converts raw issue records into model-ready examples without destroying useful GitHub issue information.

## Inputs

- Raw train CSV
- Raw test CSV
- Dataset profile from Step 02

## Important principles

- Never overwrite files in `data/raw/`.
- Preserve the original label values in an audit column or mapping.
- Do not remove meaningful technical tokens, code snippets, error messages, file paths, version strings, or stack traces without evidence that doing so helps.
- Do not use test examples to fit preprocessing rules, choose thresholds, or tune models.
- Keep preprocessing consistent between training and inference.

## Tasks

### 1. Define the input text

The model input should combine issue title and body in a consistent format, for example:
`[TITLE] {title} [BODY] {body}`

Document the exact format and use the same format in training and prediction.

### 2. Handle missing fields

Decide and document how missing titles and bodies are handled.

- Convert nulls safely.
- Avoid converting missing values into the literal string `"nan"`.
- If both title and body are empty, decide whether to drop the record or retain a defined placeholder. Quantify the impact before deciding.

### 3. Clean conservatively

Possible safe operations:

- Normalize invalid/null values.
- Normalize line endings.
- Trim accidental leading/trailing whitespace.
- Remove exact duplicate records only when the duplicate policy is documented.

Do not automatically strip Markdown, HTML, code blocks, URLs, punctuation, emojis, or stack traces. They may carry useful classification signals.

### 4. Map labels

Create a stable mapping between the four target classes and integer IDs. Example mapping (confirm actual labels first):

- Bug
- Feature / Enhancement
- Question
- Documentation

Save the mapping in a single shared module/configuration. Do not independently recreate it in multiple notebooks.

### 5. Create validation data

Split the supplied training data into train and validation sets using stratification by label, with a fixed random seed. Record:

- Seed
- Validation fraction
- Resulting row counts
- Class distribution in each split

The official test CSV remains held out and must not be used for validation or hyperparameter tuning.

### 6. Scale safely

Start with a stratified 20k–50k subset for debugging and early experiments. Keep a reproducible sampling seed. For final training, scale up as compute permits and record the exact number of examples used.

### 7. Save outputs

Suggested outputs:

```text
data/processed/
├── train_clean.csv
├── validation.csv
├── test_clean.csv
└── label_mapping.json
```

For very large files, Parquet or Hugging Face Datasets may be more efficient than CSV. Do not create multiple full-size copies unnecessarily.

## Code expectations

Implement reusable logic in:

- `reposense/data/preprocessing.py`
- `reposense/data/data_loader.py`

Notebooks should call these functions rather than contain a separate, diverging implementation.

## Deliverables

- `notebooks/02_preprocessing.ipynb`
- Reusable preprocessing and loading functions
- Label mapping file
- Processed train/validation/test artifacts or reproducible scripts to generate them
- A cleaning decision log

## Acceptance checks

- Raw files are unchanged.
- No accidental `"nan"` text is introduced.
- Label mapping is consistent across all splits.
- Train/validation split is stratified and reproducible.
- Test set remains held out.
- Running preprocessing twice with the same inputs/configuration produces the same outputs.
