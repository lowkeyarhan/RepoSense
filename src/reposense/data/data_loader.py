"""Loading processed artifacts (Step 03+). Parquet files from reposense/data/preprocessing.py."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent.parent
PROCESSED = ROOT / "data/processed"
SPLIT_FILES = {
    "train": "train_clean.parquet",
    "validation": "validation.parquet",
    "test": "test_clean.parquet",
    "sample": "sample_train_20k.parquet",
}


def load_split(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    if name not in SPLIT_FILES:
        raise ValueError(f"unknown split {name!r}; choices: {sorted(SPLIT_FILES)}")
    path = PROCESSED / SPLIT_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run: PYTHONPATH=src python -m reposense.data.preprocessing")
    return pd.read_parquet(path, columns=columns)


def label_mapping() -> dict:
    import json

    return json.loads((PROCESSED / "label_mapping.json").read_text(encoding="utf-8"))["label_mapping"]
