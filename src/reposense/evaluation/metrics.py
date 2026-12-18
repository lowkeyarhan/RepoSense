"""Shared evaluation metrics + confusion-matrix plotting (Step 04+)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from reposense.data.preprocessing import LABEL_MAPPING

LABEL_ORDER = [LABEL_MAPPING[k] for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]
LABEL_NAMES = [k for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]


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
