"""Reusable preprocessing for RepoSense (Step 03).

Conservative cleaning only: null -> "", line-ending normalization, whitespace
trim. Markdown/HTML/code/URLs/punctuation are kept (they may carry signal).
Input text format (used identically everywhere): `[TITLE] {title} [BODY] {body}`

Run directly to (re)build all processed artifacts from the raw CSVs:
    PYTHONPATH=src python -m reposense.data.preprocessing
Outputs (git-ignored, large): data/processed/{train_clean,validation,test_clean,sample_train_20k}.parquet
Tracked: data/processed/label_mapping.json, outputs/cleaning_decisions.md
Raw files in data/raw/ are only read, never written.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedShuffleSplit

# Single shared label mapping (verified against actual CSV values in Step 02).
LABEL_MAPPING = {"bug": 0, "feature": 1, "question": 2, "documentation": 3}
CLASS_NAMES = ["Bug", "Feature / Enhancement", "Question", "Documentation"]
COLUMNS = ["id", "labels", "title", "body", "author_association"]
SEED = 42
VALIDATION_FRACTION = 0.10
SAMPLE_SIZE = 20_000
CHUNK = 50_000

OUT_COLUMNS = ["id", "label", "label_id", "title", "body", "text", "author_association"]


def clean_field(value) -> str:
    """Null/NaN -> ''; normalize line endings; trim outer whitespace. Nothing else."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value)
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def build_text(title: str, body: str) -> str:
    return f"[TITLE] {title} [BODY] {body}"


def clean_chunk(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Clean one chunk, add label/label_id/text, drop rows with both fields empty.

    Returns (clean_df, n_dropped_both_empty). Raises on unmapped labels.
    """
    out = pd.DataFrame(index=df.index)
    out["id"] = pd.to_numeric(df["id"], errors="raise").astype("int64")
    out["label"] = df["labels"].astype(str)
    unknown = sorted(set(out["label"]) - set(LABEL_MAPPING))
    if unknown:
        raise ValueError(f"Unmapped label(s): {unknown}; mapping={LABEL_MAPPING}")
    out["label_id"] = out["label"].map(LABEL_MAPPING).astype("int64")
    out["title"] = df["title"].map(clean_field)
    out["body"] = df["body"].map(clean_field)
    out["author_association"] = df["author_association"].map(clean_field)
    both_empty = (out["title"] == "") & (out["body"] == "")
    dropped = int(both_empty.sum())
    out = out.loc[~both_empty].copy()
    out["text"] = [build_text(t, b) for t, b in zip(out["title"], out["body"])]
    return out[OUT_COLUMNS], dropped


def _pair_hash(title: str, body: str) -> bytes:
    return hashlib.blake2b(
        title.encode("utf-8", "surrogatepass") + b"\x00" + body.encode("utf-8", "surrogatepass"),
        digest_size=16,
    ).digest()


SCHEMA = pa.schema([
    ("id", pa.int64()), ("label", pa.string()), ("label_id", pa.int64()),
    ("title", pa.string()), ("body", pa.string()), ("text", pa.string()),
    ("author_association", pa.string()),
])


def _table_from_chunk(df: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(df[OUT_COLUMNS], schema=SCHEMA, preserve_index=False)


def _stream(path: str):
    return pd.read_csv(path, chunksize=CHUNK, dtype=str, keep_default_na=False, na_filter=False)


def _test_ids(test_path: str) -> set[str]:
    ids = set()
    for chunk in _stream(test_path):
        ids.update(chunk["id"])
    return ids


def _stratified_ids(df_ids: pd.DataFrame, train_size=None, test_size=None, seed=SEED) -> set[int]:
    """Ids of one side of a stratified shuffle split (deterministic for a seed)."""
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_size, test_size=test_size, random_state=seed)
    _tr, idx = next(splitter.split(df_ids, df_ids["label_id"]))
    chosen = idx if test_size is not None else _tr
    return set(df_ids["id"].iloc[chosen].astype(int))


def build_processed(
    raw_train: str,
    raw_test: str,
    out_dir: str,
    validation_fraction: float = VALIDATION_FRACTION,
    seed: int = SEED,
    sample_size: int | None = SAMPLE_SIZE,
    decisions_path: str | None = None,
) -> dict:
    """Build processed artifacts. Deterministic for fixed inputs/seed.

    Policy (documented in outputs/cleaning_decisions.md):
    - Train source only: drop both-empty rows; drop duplicate ids (keep first);
      drop repeated (title, body) pairs (keep first); drop rows whose id appears
      in the official test split (leakage exclusion; test itself is untouched).
    - Test: only conservative cleaning + both-empty drop. No dedup/removal, so
      final evaluation stays comparable to the official test split.
    - Split train->train/validation stratified by label, then stratified sample.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {
        "seed": seed, "validation_fraction": validation_fraction,
        "label_mapping": LABEL_MAPPING, "class_names": CLASS_NAMES,
        "train": {}, "test": {},
    }

    (out / "label_mapping.json").write_text(
        json.dumps({"label_mapping": LABEL_MAPPING, "class_names": CLASS_NAMES}, indent=2) + "\n",
        encoding="utf-8",
    )

    test_ids = _test_ids(raw_test)

    # Pass 1 (train): clean + dedup + test-id exclusion -> temp parquet.
    tmp = out / "_train_deduped.parquet"
    seen_ids: set[int] = set()
    seen_pairs: set[bytes] = set()
    t = {"raw_rows": 0, "dropped_both_empty": 0, "dropped_duplicate_id": 0,
         "dropped_duplicate_pair": 0, "dropped_test_id_overlap": 0, "kept": 0}
    with pq.ParquetWriter(tmp, SCHEMA) as w:
        for chunk in _stream(raw_train):
            t["raw_rows"] += len(chunk)
            clean, dropped_empty = clean_chunk(chunk)
            t["dropped_both_empty"] += dropped_empty
            keep = []
            for row in clean.itertuples():
                rid = int(row.id)
                if rid in seen_ids:
                    t["dropped_duplicate_id"] += 1
                elif str(rid) in test_ids:
                    t["dropped_test_id_overlap"] += 1
                else:
                    h = _pair_hash(row.title, row.body)
                    if h in seen_pairs:
                        t["dropped_duplicate_pair"] += 1
                    else:
                        seen_ids.add(rid)
                        seen_pairs.add(h)
                        keep.append(row.Index)
            kept = clean.loc[clean.index.isin(keep)]
            t["kept"] += len(kept)
            if len(kept):
                w.write_table(_table_from_chunk(kept.reset_index(drop=True)))
    stats["train"].update(t)

    # Stratified train/validation split on (id, label_id) only.
    ids = pd.read_parquet(tmp, columns=["id", "label_id"])
    val_ids = _stratified_ids(ids, test_size=validation_fraction, seed=seed)
    stats["train"]["validation_rows"] = len(val_ids)
    stats["train"]["train_rows"] = len(ids) - len(val_ids)
    stats["train"]["label_counts_trainpart"] = (
        ids.loc[~ids["id"].isin(val_ids), "label_id"].value_counts().sort_index().to_dict()
    )
    stats["train"]["label_counts_validation"] = (
        ids.loc[ids["id"].isin(val_ids), "label_id"].value_counts().sort_index().to_dict()
    )

    # Pass 2: route deduped rows into train_clean / validation parquet.
    writers = {
        "train_clean": pq.ParquetWriter(out / "train_clean.parquet", SCHEMA),
        "validation": None,
    }
    writers["validation"] = pq.ParquetWriter(
        out / "validation.parquet", writers["train_clean"].schema)
    for batch in pq.ParquetFile(tmp).iter_batches(batch_size=CHUNK):
        df = batch.to_pandas()
        is_val = df["id"].isin(val_ids)
        if is_val.any():
            writers["validation"].write_table(_table_from_chunk(df.loc[is_val].reset_index(drop=True)))
        if (~is_val).any():
            writers["train_clean"].write_table(_table_from_chunk(df.loc[~is_val].reset_index(drop=True)))
    for w in writers.values():
        w.close()
    tmp.unlink()

    # Test: clean only (no dedup/removal beyond both-empty).
    te = {"raw_rows": 0, "dropped_both_empty": 0, "kept": 0}
    with pq.ParquetWriter(out / "test_clean.parquet", writers["train_clean"].schema) as w:
        for chunk in _stream(raw_test):
            te["raw_rows"] += len(chunk)
            clean, dropped_empty = clean_chunk(chunk)
            te["dropped_both_empty"] += dropped_empty
            te["kept"] += len(clean)
            if len(clean):
                w.write_table(_table_from_chunk(clean.reset_index(drop=True)))
    stats["test"].update(te)

    # Stratified debugging sample from the train part only.
    if sample_size:
        train_ids = pd.read_parquet(out / "train_clean.parquet", columns=["id", "label_id"])
        n = min(sample_size, len(train_ids))
        sample_ids = _stratified_ids(train_ids, train_size=n, seed=seed)
        with pq.ParquetWriter(out / "sample_train_20k.parquet", writers["train_clean"].schema) as w:
            for batch in pq.ParquetFile(out / "train_clean.parquet").iter_batches(batch_size=CHUNK):
                df = batch.to_pandas()
                sel = df.loc[df["id"].isin(sample_ids)]
                if len(sel):
                    w.write_table(_table_from_chunk(sel.reset_index(drop=True)))
        stats["sample_rows"] = n

    if decisions_path:
        write_decisions(stats, decisions_path)
    return stats


def write_decisions(stats: dict, path: str) -> None:
    tr, te = stats["train"], stats["test"]
    md = f"""# Cleaning Decision Log (Step 03)

Generated by `reposense/data/preprocessing.py` (`build_processed`). Raw files in
`data/raw/` are read-only inputs and were not modified.

## Input text format

`[TITLE] {{title}} [BODY] {{body}}` — identical in training and inference
(`build_text` in `reposense/data/preprocessing.py`, column `text` in every artifact).

## Label mapping (single source: `reposense/data/preprocessing.py` → `data/processed/label_mapping.json`)

{json.dumps(stats['label_mapping'])} — bug/feature/question/documentation
(verified actual CSV spellings in Step 02), mapped to project classes
{stats['class_names']}. Original label preserved in column `label`;
unmapped labels raise an error instead of silently passing through.

## Conservative cleaning (all splits)

Null/NaN → `""` (never the literal `"nan"`); `\\r\\n`/`\\r` → `\\n`;
leading/trailing whitespace trimmed. Markdown, HTML, code blocks, URLs,
punctuation, emojis and stack traces are **kept** (may carry signal).

## Missing-field policy

Rows with **both** title and body empty are dropped (no signal to classify);
rows with only one empty are kept. Impact quantified below.

## Duplicate / leakage policy

- Train source, in this order: drop duplicate `id` (keep first), then rows
  whose `id` appears in the official test split (decontamination of training
  data only), then repeated `(title, body)` pairs (keep first). Counts below
  are sequential (each dropped row counted once, at its first matching rule),
  so they differ from the independent per-rule totals in Step 02.
- Test: **no** dedup/removal beyond both-empty drop, so final evaluation
  remains on the official test split as supplied. The 541 duplicate test ids
  found in Step 02 therefore remain and must be noted in Step 07.
- Test ids are used only to *exclude* overlapping train rows — no
  preprocessing rule, threshold or hyperparameter is fit on test data.

## Split (train source only)

Seed `{stats['seed']}`, validation fraction `{stats['validation_fraction']}`,
stratified by label. Official test is never used for validation/tuning.

## Row accounting

Train raw rows: {tr['raw_rows']:,}
- dropped both-empty: {tr['dropped_both_empty']:,}
- dropped duplicate id: {tr['dropped_duplicate_id']:,}
- dropped id in test split: {tr['dropped_test_id_overlap']:,}
- dropped duplicate (title, body) pair: {tr['dropped_duplicate_pair']:,}
- kept after cleaning/dedup: {tr['kept']:,}
- -> train_clean: {tr['train_rows']:,}
- -> validation: {tr['validation_rows']:,}
- label_id counts (train part): {tr['label_counts_trainpart']}
- label_id counts (validation): {tr['label_counts_validation']}

Test raw rows: {te['raw_rows']:,}
- dropped both-empty: {te['dropped_both_empty']:,}
- kept (test_clean): {te['kept']:,}

Stratified debugging sample (from train part only, seed `{stats['seed']}`):
{stats.get('sample_rows', 0):,} rows in `sample_train_20k.parquet`.

## Reproduce

`PYTHONPATH=src python -m reposense.data.preprocessing` — deterministic: same inputs + seed give
identical artifacts (dedup keeps first occurrence in file order).
"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(md, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent.parent
    stats = build_processed(
        str(root / "data/raw/nlbse23-issue-classification-train.csv"),
        str(root / "data/raw/nlbse23-issue-classification-test.csv"),
        str(root / "data/processed"),
        decisions_path=str(root / "outputs/cleaning_decisions.md"),
    )
    print(json.dumps({k: stats[k] for k in ("seed", "validation_fraction", "train", "test", "sample_rows")}, indent=2, default=str))


if __name__ == "__main__":
    main()
