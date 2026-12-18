"""Inference helpers (Step 08 preview): load a saved classical pipeline and predict.

The full Streamlit app lives in app/streamlit_app.py and will reuse these helpers.
"""
from pathlib import Path

import joblib

from reposense.data.preprocessing import LABEL_MAPPING, build_text

ROOT = Path(__file__).resolve().parent.parent.parent.parent
CLASSICAL_FILES = {
    "dummy": "dummy_baseline.joblib",
    "tfidf_logreg": "tfidf_logreg.joblib",
    "tfidf_linearsvc": "tfidf_linearsvc.joblib",
}
LABEL_NAMES = [k for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]


def load_classical(name: str, artifacts_dir: Path = ROOT / "artifacts" / "models" / "classical"):
    if name not in CLASSICAL_FILES:
        raise ValueError(f"unknown classical model {name!r}; choices: {sorted(CLASSICAL_FILES)}")
    return joblib.load(Path(artifacts_dir) / CLASSICAL_FILES[name])


def predict_label(model, title: str, body: str) -> str:
    pred = model.predict([build_text(title, body)])[0]
    return LABEL_NAMES[int(pred)]
