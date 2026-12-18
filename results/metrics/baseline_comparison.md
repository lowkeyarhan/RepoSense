# Baseline comparison (Step 04)

Finalists retrained on 100,000 stratified train rows (seed 42), evaluated on the
full validation split (121,148 rows). Tuning details: `baselines_tuning.csv`.

| model           | Macro-F1 | Weighted-F1 | Accuracy | train (s) | predict (s) |
| --------------- | -------- | ----------- | -------- | --------- | ----------- |
| majority        | 0.1733   | 0.3679      | 0.5306   | 0.0       | 0.0         |
| tfidf_logreg    | 0.7037   | 0.8266      | 0.8199   | 36.19     | 11.54       |
| tfidf_linearsvc | 0.7220   | 0.8411      | 0.8420   | 27.24     | 12.45       |

Winning configs: logreg `{"family": "logreg", "analyzer": "word", "ngram_range": [1, 2], "max_features": 100000, "C": 1.0, "class_weight": "balanced"}`,
linearsvc `{"family": "linearsvc", "analyzer": "word", "ngram_range": [1, 2], "max_features": 100000, "C": 0.1, "class_weight": "balanced"}`.
Official test set untouched. Reload check: {"predicted_label_id": 0, "predicted_label": "bug"}
