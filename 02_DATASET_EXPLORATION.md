# Step 02: Dataset Exploration

## Goal

Understand the actual dataset before cleaning or training. Produce a factual dataset profile and identify data-quality risks.

## Inputs

- `data/raw/nlbse23-issue-classification-train.csv`
- `data/raw/nlbse23-issue-classification-test.csv`

## Tasks

### 1. Inspect schema

Read a small sample first. Record:

- Exact column names and data types
- Number of rows in each split
- Missing-value counts
- Duplicate counts
- Unique label values
- Whether title/body are strings, nulls, or other types

Do not assume column names or label spellings from this handoff. Confirm them from the CSV.

### 2. Understand label distribution

Count examples per class and calculate percentages for train and test separately.

The known training distribution from the official dataset documentation is approximately:

- Bug: 670,951 (52.6%)
- Feature: 472,216 (37.0%)
- Question: 76,048 (6.0%)
- Documentation: 56,666 (4.4%)

Use the CSV's actual values as the source of truth and flag any discrepancy.

### 3. Inspect text

Measure:

- Empty titles and bodies
- Title/body character and token-length distributions
- Extremely long examples
- Repeated titles and repeated title/body pairs
- Language or encoding anomalies, if apparent

Manually inspect a small, representative sample from each class. Avoid printing sensitive or irrelevant user data in reports.

### 4. Check identifiers and overlap

- Check duplicate issue IDs within each split.
- Check whether issue IDs overlap between train and test.
- Do not use issue IDs as model input.
- The dataset does not provide a repository identifier in the described schema, so do not claim repository-held-out evaluation.

### 5. Create visualisations

Save useful plots under `results/plots/`:

- Class distribution
- Text-length distribution
- Missing-value summary

### 6. Write findings

Create `results/dataset_profile.md` or an equivalent report containing:

- Dataset sizes
- Schema
- Label counts and percentages
- Missing/duplicate statistics
- Text-length observations
- Potential risks and decisions needed for cleaning

## Memory constraints

The dataset is large. Do not load both full CSVs into memory without checking file size and available RAM. Use chunked Pandas reads or an appropriate streaming approach for large-file statistics.

## Deliverables

- `notebooks/01_dataset_exploration.ipynb`
- Reusable profiling code if useful
- `results/dataset_profile.md`
- Plots in `results/plots/`

## Acceptance checks

- All reported counts are computed from the supplied files or clearly identified as documentation reference values.
- Every assumed column/label has been verified.
- Test data has not been used to make model-training decisions.
