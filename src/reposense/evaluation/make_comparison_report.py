"""Build a clean, readable LLM-vs-classical comparison report (Step 05).

Reads prediction JSONLs in outputs/predictions/json/ and writes
outputs/LLM_BASELINE_COMPARISON.md. Safe to run mid-generation:
incomplete LLMs are scored only on their completed ids, with classical
models re-scored on that exact aligned subset for a fair comparison.

Run:  PYTHONPATH=src python -m reposense.evaluation.make_comparison_report
"""
import glob
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from reposense.llm_config import LLMConfig
from reposense.models.llm_baselines import slugify_model
from reposense.evaluation.score_comparison import score_predictions, LABEL_NAMES

ROOT = Path(__file__).resolve().parent.parent.parent.parent
PRED = ROOT / "outputs/predictions"
CLASSICAL = ["dummy", "tfidf_logreg", "tfidf_linearsvc"]


def load_map(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[int(rec["id"])] = rec
    return out


def main() -> None:
    cfg = LLMConfig.from_env()
    manifest = json.loads((PRED / "json" / f"llm_sample_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.json").read_text())
    sample_ids = [int(i) for i in manifest["ids"]]
    true_by_id = {int(k): v for k, v in manifest["labels_by_id"].items()}
    label_to_id = {n: i for i, n in enumerate(LABEL_NAMES)}

    classical = {n: load_map(PRED / "json" / f"classical_{n}_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl")
                 for n in CLASSICAL}

    llms: dict[str, dict[int, dict]] = {}
    for path in sorted((PRED / "json").glob(f"llm_*_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl")):
        recs = load_map(path)
        if recs:
            model = next(iter(recs.values()))["model"]
            llms[model] = recs

    # Aligned subset = sample ids completed by every present LLM (all 400 if none present).
    aligned_ids = [i for i in sample_ids if all(i in m for m in llms.values())] if llms else sample_ids
    incomplete = {m: len(sample_ids) - len(r) for m, r in llms.items()}
    missing_models = [m for m in cfg.models if m not in llms]
    in_progress = bool(llms) and (any(incomplete.values()) or missing_models)

    def ytrue(ids):
        return [label_to_id[true_by_id[i]] for i in ids]

    def preds(mapping, ids):
        return [mapping[i]["parsed_label"] for i in ids]

    full_scores = score_predictions(ytrue(sample_ids), {n: preds(m, sample_ids) for n, m in classical.items()})
    aligned_preds = {n: preds(m, aligned_ids) for n, m in classical.items()}
    for model, recs in llms.items():
        aligned_preds[model] = preds(recs, aligned_ids)
    aligned_scores = score_predictions(ytrue(aligned_ids), aligned_preds) if aligned_ids else {}
    support = Counter(true_by_id[i] for i in aligned_ids)
    step04 = json.loads((ROOT / "outputs/metrics/json/baselines_final.json").read_text())

    leader = max(aligned_scores, key=lambda m: aligned_scores[m]["macro_f1"]) if aligned_scores else "—"
    mimo = next((m for m in llms if "mimo" in m.lower()), None)
    latency_line = ""
    if mimo:
        lat = np.array([llms[mimo][i]["latency_s"] for i in aligned_ids], dtype=float)
        latency_line = f"MiMo latency (completed records): mean {lat.mean():.2f}s · p95 {np.percentile(lat, 95):.2f}s · max {lat.max():.2f}s"

    L = []
    L += ["# LLM Baseline Comparison", ""]
    L.append(f"> **Status:** {'⏳ IN PROGRESS — interim snapshot' if in_progress else '✅ Complete for models listed'}"
             f" · Updated {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    L += ["", "## TL;DR", ""]
    if aligned_scores:
        L.append(f"- Best on the aligned subset: **{leader}** (Macro-F1 {aligned_scores[leader]['macro_f1']:.4f}).")
    if mimo:
        L.append(f"- MiMo-V2.6 (local Ollama) generation: **{len(llms[mimo])}/400** records so far"
                 + (f" — {incomplete[mimo]} remaining." if incomplete[mimo] else " — complete."))
    if missing_models:
        L.append(f"- Not yet generated: {', '.join(missing_models)}.")
    L += ["", "## What data was used?", "",
          f"- Fixed validation sample: **{cfg.sample_per_class} issues per class × 4 classes = {len(sample_ids)}**, seed `{cfg.sample_seed}` (balanced).",
          f"- Manifest: `llm_sample_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.json` (exact IDs every model was scored on).",
          f"- Aligned subset used below: **{len(aligned_ids)} issues** completed by all present LLMs — counts by true class: "
          + ", ".join(f"{c}={support.get(c, 0)}" for c in LABEL_NAMES) + ".",
          ""]
    if len(aligned_ids) < len(sample_ids):
        L.append("> ⚠️ Aligned subset is **not balanced yet** (sample order is label-grouped and generation is in progress). "
                 "A class with 0 examples in the subset gets F1 = 0 for every model, depressing all Macro-F1 values equally — "
                 "compare models *within* a table, never across different-n tables.")
        L.append("")
    L += ["## Main scores — classical models on the full sample (complete)", "",
          "| Model | Macro-F1 | Weighted-F1 | Accuracy |", "|---|---|---|---|"]
    for n, s in full_scores.items():
        L.append(f"| {n} | {s['macro_f1']:.4f} | {s['weighted_f1']:.4f} | {s['accuracy']:.4f} |")
    L += ["", "## Main scores — aligned subset (classical vs LLM, same IDs)", "",
          "| Model | Macro-F1 | Weighted-F1 | Accuracy | Invalid outputs |", "|---|---|---|---|---|"]
    for n, s in aligned_scores.items():
        L.append(f"| {n} | {s['macro_f1']:.4f} | {s['weighted_f1']:.4f} | {s['accuracy']:.4f} | {s['invalid_count']}/{s['n']} |")
    if latency_line:
        L += ["", latency_line]
    L += ["", "## Per-class metrics — aligned subset", "",
          "| Model | Class | n (true) | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    for n, s in aligned_scores.items():
        for cls in LABEL_NAMES:
            pc = s["per_class"][cls]
            L.append(f"| {n} | {cls} | {support.get(cls, 0)} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1-score']:.4f} |")
    L += ["", "## Context only — Step 04 full validation (121,148 rows)", "",
          "Different denominator (full validation). **Do not compare directly** with the sample tables above.", "",
          "| Model | Macro-F1 | Weighted-F1 | Accuracy |", "|---|---|---|---|"]
    for n in ["dummy", "logreg", "linearsvc"]:
        s = step04[n]
        L.append(f"| {n} | {s['macro_f1']:.4f} | {s['weighted_f1']:.4f} | {s['accuracy']:.4f} |")
    L += ["", "## Files & reproducibility", "",
          "- Classical predictions (400 each): `classical_dummy_100perclass_seed42.jsonl`, `classical_tfidf_logreg_…`, `classical_tfidf_linearsvc_…`",
          "- LLM predictions: one `llm_<model>_100perclass_seed42.jsonl` per model, unified 10-field schema, no reasoning field.",
          "- Regenerate this report anytime: `PYTHONPATH=src python -m reposense.evaluation.make_comparison_report`",
          "- Generate LLM predictions: `PYTHONPATH=src python -m reposense.models.llm_baselines --only A|B` (checkpointed/resumable per model).",
          "- Invalid LLM parses count as errors (never silently dropped). Models are zero-shot prompted, not fine-tuned.",
          ""]
    out = ROOT / "outputs" / "LLM_BASELINE_COMPARISON.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text())


if __name__ == "__main__":
    main()
