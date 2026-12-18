"""Score classical + LLM predictions on the SAME fixed validation sample (Step 05).

Apples-to-apples rule: every model is scored on the identical sample ids
(select_sample in llm_baselines: balanced, seed from .env). Classical
full-validation results from Step 04 are NOT used here. LLM invalid parses
count as errors (pred=-1); classical models always emit a label.

Prereq: prediction JSONL files from `PYTHONPATH=src python -m reposense.models.llm_baselines` exist.
Run:  PYTHONPATH=src python -m reposense.evaluation.score_comparison
Outputs: outputs/predictions/json/classical_<model>_*.jsonl (one per classical model,
same RESPONSE_FIELDS schema as the LLM JSONL files),
outputs/predictions/csv/classical_and_llm_on_sample.csv,
outputs/metrics/json/step05_comparison.json, outputs/metrics/csv/step05_comparison.csv,
outputs/metrics/step05_comparison.md, outputs/plots/confusion_sample_*.png
"""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from reposense.models.llm_baselines import RESPONSE_FIELDS, select_sample, slugify_model
from reposense.llm_config import LLMConfig
from reposense.data.preprocessing import LABEL_MAPPING
from reposense.evaluation.metrics import metrics_dict, save_confusion

ROOT = Path(__file__).resolve().parent.parent.parent.parent
LABEL_NAMES = [k for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]
CLASSICAL_MODELS = {
    "dummy": "dummy_baseline.joblib",
    "tfidf_logreg": "tfidf_logreg.joblib",
    "tfidf_linearsvc": "tfidf_linearsvc.joblib",
}


def score_predictions(y_true, preds_by_model: dict[str, list]) -> dict:
    """Metrics per model. preds entries are label ids or None (invalid -> counted wrong)."""
    y_true = np.asarray(y_true)
    out = {}
    for name, preds in preds_by_model.items():
        y_pred = np.array([LABEL_NAMES.index(p) if isinstance(p, str) else -1 if p is None else int(p)
                           for p in preds])
        invalid = int((y_pred == -1).sum())
        m = metrics_dict(y_true, y_pred)
        out[name] = {
            "n": int(len(y_true)), "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "accuracy": m["accuracy"], "per_class": m["per_class"],
            "confusion_matrix_parsed_only": m["confusion_matrix"],
            "invalid_count": invalid, "invalid_rate": round(invalid / max(len(y_true), 1), 4),
        }
    return out


def classical_predictions(sample: pd.DataFrame, models_dir: Path = ROOT / "artifacts" / "models" / "classical") -> tuple[dict[str, list[int]], dict[str, float]]:
    """Predictions + total predict time (s) per classical model on the sample."""
    preds, times = {}, {}
    for name, fname in CLASSICAL_MODELS.items():
        model = joblib.load(models_dir / fname)
        t0 = time.perf_counter()
        preds[name] = [int(x) for x in model.predict(sample["text"].tolist())]
        times[name] = time.perf_counter() - t0
    return preds, times


def llm_predictions(sample: pd.DataFrame, cfg: LLMConfig, predictions_dir: Path = ROOT / "outputs/predictions") -> dict[str, list]:
    """Parsed labels from LLM JSONL files, aligned to sample order. Asserts schema + completeness."""
    preds = {}
    sample_ids = [int(i) for i in sample["id"]]
    for model in cfg.models:
        path = predictions_dir / "json" / f"llm_{slugify_model(model)}_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run: PYTHONPATH=src python -m reposense.models.llm_baselines")
        by_id = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            assert list(rec.keys()) == list(RESPONSE_FIELDS), f"schema drift in {path}: {list(rec.keys())}"
            by_id[int(rec["id"])] = rec["parsed_label"]
        missing = [i for i in sample_ids if i not in by_id]
        if missing:
            raise ValueError(f"{path}: {len(missing)} sample ids missing (incomplete generation)")
        extra = [i for i in by_id if i not in set(sample_ids)]
        if extra:
            raise ValueError(f"{path}: {len(extra)} ids not in the fixed sample (misaligned generation)")
        preds[model] = [by_id[i] for i in sample_ids]
    return preds


def write_classical_jsonl(sample: pd.DataFrame, preds: dict, times: dict,
                          cfg: LLMConfig, pred_dir: Path) -> list[Path]:
    """One JSONL per classical model, same RESPONSE_FIELDS schema as the LLMs."""
    (pred_dir / "json").mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, ps in preds.items():
        path = pred_dir / "json" / f"classical_{name}_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl"
        amortized = round(times[name] / max(len(ps), 1), 4)  # batch predict time / n
        with path.open("w", encoding="utf-8") as fh:
            for (_, row), p in zip(sample.iterrows(), ps):
                label = LABEL_NAMES[int(p)]
                rec = {"id": int(row["id"]), "model": name, "true_label": row["label"],
                       "true_label_id": int(row["label_id"]), "raw_output": label,
                       "parsed_label": label, "parse_status": "exact", "finish_reason": None,
                       "latency_s": amortized, "attempts": 1}
                assert list(rec.keys()) == list(RESPONSE_FIELDS)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written.append(path)
    return written


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--classical-only", action="store_true",
                    help="only (re)generate classical JSONL predictions on the sample; no scoring")
    args = ap.parse_args()
    cfg = LLMConfig.from_env()
    if args.classical_only:
        cfg.validate(require_key=False)
        sample = select_sample(cfg.sample_per_class, cfg.sample_seed)
        cpreds, ctimes = classical_predictions(sample)
        for path in write_classical_jsonl(sample, cpreds, ctimes, cfg, ROOT / "outputs/predictions"):
            print(f"{path.name}: {sum(1 for _ in path.open(encoding='utf-8'))} records")
        return
    cfg.validate()
    sample = select_sample(cfg.sample_per_class, cfg.sample_seed)
    y_true = sample["label_id"].astype(int).to_numpy()

    preds: dict[str, list] = {}
    classical_preds, classical_times = classical_predictions(sample)
    preds.update(classical_preds)
    preds.update(llm_predictions(sample, cfg))

    scores = score_predictions(y_true, preds)
    invalid_by_model = {m: s["invalid_count"] for m, s in scores.items()}

    pred_dir = ROOT / "outputs/predictions"
    metrics_dir = ROOT / "outputs/metrics"
    plots_dir = ROOT / "outputs/plots"
    for d in (pred_dir, metrics_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    wide = {"id": sample["id"].tolist(), "true_label": sample["label"].tolist()}
    for name, ps in preds.items():
        wide[name] = [LABEL_NAMES[int(p)] if isinstance(p, (int, np.integer)) else p for p in ps]
    (pred_dir / "csv").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(wide).to_csv(pred_dir / "csv" / "classical_and_llm_on_sample.csv", index=False)

    # Per-model classical JSONL files in the same unified schema as the LLMs.
    write_classical_jsonl(sample, classical_preds, classical_times, cfg, pred_dir)

    for name, s in scores.items():
        save_confusion(s["confusion_matrix_parsed_only"],
                       f"{name} (fixed validation sample n={s['n']})",
                       plots_dir / f"confusion_sample_{slugify_model(name)}.png")

    order = ["dummy", "tfidf_logreg", "tfidf_linearsvc", *cfg.models]
    rows = [{"model": m, "n": scores[m]["n"], "macro_f1": scores[m]["macro_f1"],
             "weighted_f1": scores[m]["weighted_f1"], "accuracy": scores[m]["accuracy"],
             "invalid": scores[m]["invalid_count"], "invalid_rate": scores[m]["invalid_rate"]}
            for m in order]
    (metrics_dir / "csv").mkdir(parents=True, exist_ok=True)
    (metrics_dir / "json").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_dir / "csv" / "step05_comparison.csv", index=False)

    summary = {
        "sample": {"split": "validation", "per_class": cfg.sample_per_class, "seed": cfg.sample_seed,
                   "n": int(len(sample)), "ids_sha256": hashlib.sha256(
                       ",".join(map(str, sorted(int(i) for i in sample["id"]))).encode()).hexdigest()[:16]},
        "note": "All models scored on identical sample ids. Step 04 full-validation (121,148) "
                "numbers are a different denominator and must not be compared directly with these.",
        "results": scores,
        "invalid_by_model": invalid_by_model,
    }
    (metrics_dir / "json" / "step05_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = ["# Step 05 comparison — same sample for every model", "",
          f"Fixed balanced validation sample: {cfg.sample_per_class}/class (n={len(sample)}), seed {cfg.sample_seed}.",
          "Classical pipelines: Step 04 saved artifacts. LLMs: zero-shot prompted (not fine-tuned).",
          "Invalid LLM outputs counted as errors.", "",
          "| model | Macro-F1 | Weighted-F1 | Accuracy | Invalid |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['accuracy']:.4f} | {r['invalid']}/{r['n']} |")
    md += ["", "Per-class precision/recall/F1 and confusion matrices: step05_comparison.json / outputs/plots/confusion_sample_*.png.", ""]
    (metrics_dir / "step05_comparison.md").write_text("\n".join(md), encoding="utf-8")
    for r in rows:
        print(f"{r['model']:35s} macroF1={r['macro_f1']:.4f} acc={r['accuracy']:.4f} invalid={r['invalid']}")


if __name__ == "__main__":
    main()
