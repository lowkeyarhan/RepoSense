# RepoSense Dataset Profile (Step 02)

Computed by `src/profile_data.py` streaming both raw CSVs in chunks
(no full file loaded into memory). Test-split numbers below are descriptive
only — no training/cleaning decisions were derived from test data.

## Sizes and schema

- Train: `data/raw/nlbse23-issue-classification-train.csv` — **1,275,881 rows**
- Test: `data/raw/nlbse23-issue-classification-test.csv` — **142,320 rows**
- Columns (both files, verified): `id, labels, title, body, author_association`
- Types: `id` integer-like in 1,275,881/1,275,881 train rows
  and 142,320/142,320 test rows; all other columns text.
  Files decode as strict UTF-8. Rows containing U+FFFD: train {'title': 15, 'body': 487},
  test {'title': 0, 'body': 62}.

## Label distribution

Train:

| label         | rows   | %     |
| ------------- | ------ | ----- |
| bug           | 670951 | 52.59 |
| feature       | 472216 | 37.01 |
| question      | 76048  | 5.96  |
| documentation | 56666  | 4.44  |

Test:

| label         | rows  | %     |
| ------------- | ----- | ----- |
| bug           | 74781 | 52.54 |
| feature       | 52797 | 37.1  |
| question      | 8490  | 5.97  |
| documentation | 6252  | 4.39  |

Doc reference (handoff): bug 670,951 / feature 472,216 / question 76,048 /
documentation 56,666 in train. **Computed train counts match the reference
exactly** (lowercase label spellings as in the tables above).

## Missing values (blank or whitespace-only)

| column             | train missing | test missing |
| ------------------ | ------------- | ------------ |
| id                 | 0             | 0            |
| labels             | 0             | 0            |
| title              | 1             | 0            |
| body               | 4686          | 465          |
| author_association | 0             | 0            |

## Duplicates and identifiers

- Duplicate `id` within train: 33,353; within test: 541
- Repeated titles (rows beyond first occurrence): train 92,844, test 4,330
- Repeated (title, body) pairs: train 53,459, test 1,948
- Train/test `id` overlap: **6,866 ids** present in both splits.
- `id` must not be used as model input. No repository identifier exists in this
  schema, so repository-held-out evaluation cannot be claimed.

## Text lengths

Train title chars: mean 47.8, p99 123, max 994.
Train body chars: mean 1208.3, p50 490, p99 12359, max 259159.
Bodies over 10,000 chars: train 17,204, test 1,889;
over 50,000 chars: train 1,515, test 182.

| stat | body_chars |
| ---- | ---------- |
| mean | 1208.3     |
| p50  | 490        |
| p90  | 2272       |
| p95  | 3835       |
| p99  | 12359      |
| max  | 259159     |

Mean body chars by label (train): {"bug": 1692.3, "documentation": 606.4, "feature": 571.6, "question": 1340.9}.
Author association (train): {"NONE": 539679, "CONTRIBUTOR": 238469, "OWNER": 204397, "MEMBER": 165619, "COLLABORATOR": 127563, "MANNEQUIN": 154}.

Plots: `results/plots/class_distribution.png`, `results/plots/text_length.png`,
`results/plots/missing_values.png`.

## Risks / decisions needed for cleaning (Step 03)

- Severe class imbalance (see tables) -> macro-F1 is the primary metric; consider
  class weighting / resampling on the _training_ split only.
- Very long bodies (p99/max above) -> cap token length for DistilBERT (512 tokens
  will truncate most long bodies; decide title+body truncation strategy in Step 06).
- Empty/whitespace titles or bodies (see missing table) -> drop or keep-with-placeholder
  decision in Step 03, applied identically to train/test transforms.
- Repeated titles/pairs and any train/test id overlap (above) -> deduplication
  decision in Step 03; near-duplicates across splits would inflate test scores.
- Label strings are dataset-native spellings (see tables) -> map explicitly to the
  four project classes in Step 03 and assert no unmapped labels remain.
