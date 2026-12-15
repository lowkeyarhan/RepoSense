"""Classical ML baselines for RepoSense (Step 04).

Protocol (leakage-safe):
 1. Tuning experiments train on the stratified 20k sample (from train_clean)
    and are scored on a stratified 10k subset of validation.
 2. The winning config per family (LogReg, LinearSVC) is retrained on a
    stratified 100k subset of train_clean (vocabulary widened to 100k) and
    evaluated once on the FULL validation split.
 3. The official test split is never loaded here.

Run:  python src/train_baselines.py
Artifacts: models/*.joblib, results/metrics/baselines_*.json/csv,
baseline_comparison.md, results/plots/confusion_*.png
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

from data_loader import PROCESSED, SPLIT_FILES
from preprocessing import LABEL_MAPPING

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
LABEL_ORDER = [LABEL_MAPPING[k] for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]
LABEL_NAMES = [k for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]

# Small, documented tuning grid. class_weight is a deliberate experiment axis.
TUNING_CONFIGS = [
    {"family": "logreg", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 1.0, "class_weight": None},
    {"family": "logreg", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 10.0, "class_weight": None},
    {"family": "logreg", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 1.0, "class_weight": "balanced"},
    {"family": "logreg", "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 50_000, "C": 1.0, "class_weight": None},
    {"family": "logreg", "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 50_000, "C": 10.0, "class_weight": "balanced"},
    {"family": "linearsvc", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 0.1, "class_weight": None},
    {"family": "linearsvc", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 1.0, "class_weight": None},
    {"family": "linearsvc", "analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000, "C": 0.1, "class_weight": "balanced"},
    {"family": "linearsvc", "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 50_000, "C": 0.1, "class_weight": None},
    {"family": "linearsvc", "analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 50_000, "C": 1.0, "class_weight": "balanced"},
]
FINAL_TRAIN_SIZE = 100_000
FINAL_MAX_FEATURES = 100_000
VAL_SUBSET_SIZE = 10_000


def load_texts(split: str, n: int | None = None, seed: int = SEED):
    """(texts, label_ids) for a split; stratified sample of n rows if requested.

    Reads only id/label_id to choose the sample, then streams text in batches.
    """
    path = PROCESSED / SPLIT_FILES[split]
    keep_ids = None
    if n is not None:
        meta = pd.read_parquet(path, columns=["id", "label_id"])
        if n < len(meta):
            idx = next(StratifiedShuffleSplit(
                n_splits=1, train_size=n, random_state=seed).split(meta, meta["label_id"]))[0]
            keep_ids = set(meta["id"].iloc[idx].astype(int))
    texts, labels = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=["id", "text", "label_id"]):
        df = batch.to_pandas()
        if keep_ids is not None:
            df = df[df["id"].isin(keep_ids)]
        texts.extend(df["text"].tolist())
        labels.extend(df["label_id"].astype(int).tolist())
    return texts, np.array(labels)


def make_pipeline(cfg: dict) -> Pipeline:
    tfidf = TfidfVectorizer(
        analyzer=cfg["analyzer"], ngram_range=tuple(cfg["ngram_range"]),
        max_features=cfg["max_features"], min_df=2, sublinear_tf=True,
        dtype=np.float32, lowercase=True,
    )
    if cfg["family"] == "logreg":
        clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                                 max_iter=1000, solver="lbfgs", random_state=SEED)
    else:
        clf = LinearSVC(C=cfg["C"], class_weight=cfg["class_weight"],
                        max_iter=3000, random_state=SEED)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def metrics_dict(y_true, y_pred) -> dict:
    report = classification_report(y_true, y_pred, labels=LABEL_ORDER,
                                   target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    per_class = {name: {k: round(float(report[name][k]), 4) for k in ("precision", "recall", "f1-score")}
                 for name in LABEL_NAMES}
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist(),
    }


def save_confusion(cm, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(4), LABEL_NAMES, rotation=30, ha="left")
    ax.set_yticks(range(4), LABEL_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    thresh = np.max(cm) / 2 if np.max(cm) else 0
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                    color="white" if cm[i][j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fit_predict(model, X_train, y_train, X_eval):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(X_eval)
    return pred, round(train_time, 2), round(time.perf_counter() - t0, 2)


def _config_row(cfg, train_n, eval_n, train_time, predict_time, metrics):
    return {
        "model": cfg["family"], "analyzer": cfg["analyzer"],
        "ngram_range": "-".join(map(str, cfg["ngram_range"])),
        "max_features": cfg["max_features"], "C": cfg["C"],
        "class_weight": cfg["class_weight"] or "none",
        "train_rows": train_n, "eval_rows": eval_n, "seed": SEED,
        "train_time_s": train_time, "predict_time_s": predict_time,
        "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
    }


def run_all(tuning_configs=TUNING_CONFIGS, final_train_size=FINAL_TRAIN_SIZE,
            val_subset_size=VAL_SUBSET_SIZE, final_max_features=FINAL_MAX_FEATURES) -> dict:
    models_dir = ROOT / "models"
    metrics_dir = ROOT / "results/metrics"
    plots_dir = ROOT / "results/plots"
    for d in (models_dir, metrics_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- Tuning phase: 20k train sample -> 10k validation subset ---
    from data_loader import load_split
    sample = load_split("sample", columns=["text", "label_id"])
    X_tr_tune, y_tr_tune = sample["text"].tolist(), sample["label_id"].to_numpy()
    X_va_sub, y_va_sub = load_texts("validation", n=val_subset_size)

    dummy = DummyClassifier(strategy="most_frequent")
    pred, tt, pt = _fit_predict(dummy, X_tr_tune, y_tr_tune, X_va_sub)
    majority_tuning = {"model": "majority", "train_time_s": tt, "predict_time_s": pt,
                       **metrics_dict(y_va_sub, pred)}

    tuning_rows, fitted = [], {}
    for cfg in tuning_configs:
        pipe = make_pipeline(cfg)
        pred, tt, pt = _fit_predict(pipe, X_tr_tune, y_tr_tune, X_va_sub)
        m = metrics_dict(y_va_sub, pred)
        row = _config_row(cfg, len(X_tr_tune), len(X_va_sub), tt, pt, m)
        tuning_rows.append({**row, "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"]})
        fitted[id(cfg)] = pipe
        print(f"tuning {row['model']:10s} {row['analyzer']:8s} C={row['C']:<5} cw={row['class_weight']:9s} macroF1={row['macro_f1']:.4f} ({tt}s)")

    best = {}
    for fam in ("logreg", "linearsvc"):
        best[fam] = max((r for r in tuning_rows if r["model"] == fam), key=lambda r: r["macro_f1"])
    tuning_summary = {"majority": majority_tuning, "experiments": tuning_rows,
                      "best": best, "train_rows": len(X_tr_tune), "val_subset_rows": len(X_va_sub),
                      "seed": SEED}
    (metrics_dir / "baselines_tuning.json").write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("per_class", "confusion_matrix")}
                  for r in tuning_rows]).to_csv(metrics_dir / "baselines_tuning.csv", index=False)

    # --- Final phase: retrain winners on 100k train, evaluate on FULL validation ---
    cfg_by_key = {(c["family"], c["analyzer"], c["C"], c["class_weight"]): c for c in tuning_configs}
    X_train, y_train = load_texts("train", n=final_train_size)
    X_val, y_val = load_texts("validation")
    finals = {}
    for fam, out_name in (("logreg", "tfidf_logreg"), ("linearsvc", "tfidf_linearsvc")):
        b = best[fam]
        cfg = dict(cfg_by_key[(fam, b["analyzer"], b["C"],
                               None if b["class_weight"] == "none" else b["class_weight"])])
        cfg["max_features"] = final_max_features  # widen vocab at scale; recorded below
        pipe = make_pipeline(cfg)
        pred, tt, pt = _fit_predict(pipe, X_train, y_train, X_val)
        m = metrics_dict(y_val, pred)
        finals[fam] = {"config": {**cfg, "ngram_range": list(cfg["ngram_range"])},
                       "train_rows": len(X_train), "eval_rows": len(X_val), "seed": SEED,
                       "train_time_s": tt, "predict_time_s": pt, **m}
        joblib.dump(pipe, models_dir / f"{out_name}.joblib")
        save_confusion(m["confusion_matrix"], f"{fam} (full validation)", plots_dir / f"confusion_{fam}.png")
        print(f"final  {fam:10s} macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} fit={tt}s predict={pt}s")

    dummy_full = DummyClassifier(strategy="most_frequent")
    t0 = time.perf_counter(); dummy_full.fit(X_train, y_train); tt = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter(); pred = dummy_full.predict(X_val); pt = round(time.perf_counter() - t0, 2)
    majority_full = {"model": "majority", "majority_label": LABEL_NAMES[int(dummy_full.predict(["x"])[0])],
                     "train_rows": len(X_train), "eval_rows": len(X_val), "seed": SEED,
                     "train_time_s": tt, "predict_time_s": pt, **metrics_dict(y_val, pred)}
    joblib.dump(dummy_full, models_dir / "majority_baseline.joblib")
    save_confusion(majority_full["confusion_matrix"], "majority (full validation)", plots_dir / "confusion_majority.png")

    # Reload sanity check on the saved LogReg pipeline.
    reloaded = joblib.load(models_dir / "tfidf_logreg.joblib")
    probe = reloaded.predict(["[TITLE] App crashes on startup [BODY] NullPointerException in login screen"])
    reload_check = {"predicted_label_id": int(probe[0]), "predicted_label": LABEL_NAMES[int(probe[0])]}

    final_summary = {"majority": majority_full, "logreg": finals["logreg"],
                     "linearsvc": finals["linearsvc"], "reload_check": reload_check}
    (metrics_dir / "baselines_final.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    comp = pd.DataFrame([
        {"model": "majority", **{k: majority_full[k] for k in ("macro_f1", "weighted_f1", "accuracy", "train_time_s", "predict_time_s")}},
        {"model": "tfidf_logreg", **{k: finals["logreg"][k] for k in ("macro_f1", "weighted_f1", "accuracy", "train_time_s", "predict_time_s")}},
        {"model": "tfidf_linearsvc", **{k: finals["linearsvc"][k] for k in ("macro_f1", "weighted_f1", "accuracy", "train_time_s", "predict_time_s")}},
    ])
    comp.to_csv(metrics_dir / "baseline_comparison.csv", index=False)
    md = ["# Baseline comparison (Step 04)", "",
          "Finalists retrained on 100,000 stratified train rows (seed 42), evaluated on the",
          "full validation split (121,148 rows). Tuning details: `baselines_tuning.csv`.", "",
          "| model | Macro-F1 | Weighted-F1 | Accuracy | train (s) | predict (s) |",
          "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        md.append(f"| {r['model']} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['accuracy']:.4f} | {r['train_time_s']} | {r['predict_time_s']} |")
    md += ["", f"Winning configs: logreg `{json.dumps(finals['logreg']['config'])}`,",
           f"linearsvc `{json.dumps(finals['linearsvc']['config'])}`.",
           "Official test set untouched. Reload check: " + json.dumps(reload_check), ""]
    (metrics_dir / "baseline_comparison.md").write_text("\n".join(md), encoding="utf-8")
    return {"tuning": tuning_summary, "final": final_summary, "comparison": comp}


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
