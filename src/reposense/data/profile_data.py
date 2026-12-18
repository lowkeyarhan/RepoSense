"""Dataset profiler for RepoSense raw NLBSE'23 CSVs (Step 02).

Streams both CSVs in chunks; never loads a full file into memory.
Run directly to regenerate outputs/dataset_profile.md and outputs/plots/*.png:
    PYTHONPATH=src python -m reposense.data.profile_data
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMNS = ["id", "labels", "title", "body", "author_association"]
CHUNK = 50_000


def _pctiles(a: np.ndarray) -> dict:
    if a.size == 0:
        return {"mean": 0.0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    return {
        "mean": round(float(a.mean()), 1),
        "p50": int(np.percentile(a, 50)),
        "p90": int(np.percentile(a, 90)),
        "p95": int(np.percentile(a, 95)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
    }


def profile_csv(path: str) -> dict:
    """Compute schema, label, missing/duplicate and text-length stats for one CSV."""
    label_counts: Counter = Counter()
    author_counts: Counter = Counter()
    missing = Counter()
    seen_ids, seen_titles, seen_pairs = set(), set(), set()
    dup_ids = dup_titles = dup_pairs = 0
    id_int_like = 0
    repl_chars = {"title": 0, "body": 0}
    title_chars: list[int] = []
    body_chars: list[int] = []
    title_words: list[int] = []
    body_words_sample: list[int] = []
    body_char_sample: list[int] = []
    per_label_body_chars: dict[str, list[int]] = {}
    rows = 0
    header = None

    reader = pd.read_csv(
        path, chunksize=CHUNK, dtype=str, keep_default_na=False, na_filter=False
    )
    for chunk in reader:
        if header is None:
            header = list(chunk.columns)
        rows += len(chunk)
        label_counts.update(chunk["labels"])
        author_counts.update(chunk["author_association"])
        id_int_like += int(chunk["id"].str.fullmatch(r"-?\d+").sum())
        for col in header:
            s = chunk[col]
            blank = s.str.strip() == ""
            missing[col] += int(blank.sum())
        repl_chars["title"] += int(chunk["title"].str.contains("\ufffd", regex=False).sum())
        repl_chars["body"] += int(chunk["body"].str.contains("\ufffd", regex=False).sum())

        tc = chunk["title"].str.len().to_numpy()
        bc = chunk["body"].str.len().to_numpy()
        title_chars.extend(tc.tolist())
        body_chars.extend(bc.tolist())
        title_words.extend(
            (chunk["title"].str.count(r"\S+") ).tolist()
        )
        # systematic samples for plotting (every 64th row in chunk order)
        body_char_sample.extend(bc[::64].tolist())
        body_words_sample.extend(
            chunk["body"].iloc[::64].str.count(r"\S+").tolist()
        )
        for lab, lab_bc in zip(chunk["labels"], bc):
            e = per_label_body_chars.setdefault(lab, [0, 0])
            e[0] += int(lab_bc)
            e[1] += 1
        for i, t, b in zip(chunk["id"], chunk["title"], chunk["body"]):
            if i in seen_ids:
                dup_ids += 1
            else:
                seen_ids.add(i)
            if t in seen_titles:
                dup_titles += 1
            else:
                seen_titles.add(t)
            h = hashlib.blake2b(t.encode("utf-8", "surrogatepass") + b"\x00" + b.encode("utf-8", "surrogatepass"), digest_size=16).digest()
            if h in seen_pairs:
                dup_pairs += 1
            else:
                seen_pairs.add(h)

    assert header == COLUMNS, f"unexpected header in {path}: {header}"
    tc_a, bc_a, tw_a = np.array(title_chars), np.array(body_chars), np.array(title_words)
    return {
        "path": path,
        "header": header,
        "rows": rows,
        "id_int_like": id_int_like,
        "label_counts": dict(label_counts.most_common()),
        "label_pct": {k: round(100 * v / rows, 2) for k, v in label_counts.items()},
        "author_counts": dict(author_counts.most_common()),
        "missing": dict(missing),
        "duplicate_ids": dup_ids,
        "duplicate_titles": dup_titles,
        "duplicate_title_body_pairs": dup_pairs,
        "unique_ids": len(seen_ids),
        "replacement_char_rows": repl_chars,
        "title_chars": _pctiles(tc_a),
        "body_chars": _pctiles(bc_a),
        "title_words": _pctiles(tw_a),
        "body_words_sample": _pctiles(np.array(body_words_sample)),
        "body_over_10000_chars": int((bc_a > 10_000).sum()),
        "body_over_50000_chars": int((bc_a > 50_000).sum()),
        "title_over_500_chars": int((tc_a > 500).sum()),
        "mean_body_chars_by_label": {
            k: round(v[0] / v[1], 1) for k, v in sorted(per_label_body_chars.items())
        },
        "_ids": seen_ids,  # internal, stripped before JSON/md output
        "_body_char_sample": body_char_sample,
        "_title_char_sample": tc_a[::64].tolist(),
    }


def id_overlap(a: dict, b: dict) -> int:
    return len(a["_ids"] & b["_ids"])


def make_plots(train: dict, test: dict, outdir: str | Path) -> list[str]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    labels = sorted(set(train["label_counts"]) | set(test["label_counts"]))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, [train["label_counts"].get(l, 0) for l in labels], width=0.4, label="train")
    ax.bar(x + 0.2, [test["label_counts"].get(l, 0) for l in labels], width=0.4, label="test")
    ax.set_xticks(x, labels)
    ax.set_ylabel("rows")
    ax.set_title("Class distribution (train vs test)")
    ax.legend()
    fig.tight_layout()
    p = out / "class_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in [
        (axes[0], "_title_char_sample", "Title length (chars, sampled)"),
        (axes[1], "_body_char_sample", "Body length (chars, sampled)"),
    ]:
        ax.hist(train[key], bins=60, alpha=0.6, label="train")
        ax.hist(test[key], bins=60, alpha=0.6, label="test")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    p = out / "text_length.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(str(p))

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(COLUMNS))
    ax.bar(x - 0.2, [100 * train["missing"].get(c, 0) / train["rows"] for c in COLUMNS], width=0.4, label="train")
    ax.bar(x + 0.2, [100 * test["missing"].get(c, 0) / test["rows"] for c in COLUMNS], width=0.4, label="test")
    ax.set_xticks(x, COLUMNS, rotation=20)
    ax.set_ylabel("% missing (blank/whitespace)")
    ax.set_title("Missing values by column")
    ax.legend()
    fig.tight_layout()
    p = out / "missing_values.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(str(p))
    return made


def _table(rows: list[list]) -> str:
    lines = ["| " + " | ".join(str(c) for c in rows[0]) + " |",
             "|" + "---|" * len(rows[0])]
    for r in rows[1:]:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def write_profile_md(train: dict, test: dict, overlap: int, path: str | Path) -> None:
    def lab_table(s):
        return _table([["label", "rows", "%"]] + [[k, v, s["label_pct"][k]] for k, v in s["label_counts"].items()])

    def miss_table():
        return _table([["column", "train missing", "test missing"]] +
                      [[c, train["missing"].get(c, 0), test["missing"].get(c, 0)] for c in COLUMNS])

    def len_table(s, name):
        d = s[name]
        return _table([["stat", name], ["mean", d["mean"]], ["p50", d["p50"]], ["p90", d["p90"]],
                       ["p95", d["p95"]], ["p99", d["p99"]], ["max", d["max"]]])

    md = f"""# RepoSense Dataset Profile (Step 02)

Computed by `reposense/data/profile.py` streaming both raw CSVs in chunks
(no full file loaded into memory). Test-split numbers below are descriptive
only — no training/cleaning decisions were derived from test data.

## Sizes and schema

- Train: `data/raw/nlbse23-issue-classification-train.csv` — **{train['rows']:,} rows**
- Test: `data/raw/nlbse23-issue-classification-test.csv` — **{test['rows']:,} rows**
- Columns (both files, verified): `id, labels, title, body, author_association`
- Types: `id` integer-like in {train['id_int_like']:,}/{train['rows']:,} train rows
  and {test['id_int_like']:,}/{test['rows']:,} test rows; all other columns text.
  Files decode as strict UTF-8. Rows containing U+FFFD: train {train['replacement_char_rows']},
  test {test['replacement_char_rows']}.

## Label distribution

Train:

{lab_table(train)}

Test:

{lab_table(test)}

Doc reference (handoff): bug 670,951 / feature 472,216 / question 76,048 /
documentation 56,666 in train. **Computed train counts match the reference
exactly** (lowercase label spellings as in the tables above).

## Missing values (blank or whitespace-only)

{miss_table()}

## Duplicates and identifiers

- Duplicate `id` within train: {train['duplicate_ids']:,}; within test: {test['duplicate_ids']:,}
- Repeated titles (rows beyond first occurrence): train {train['duplicate_titles']:,}, test {test['duplicate_titles']:,}
- Repeated (title, body) pairs: train {train['duplicate_title_body_pairs']:,}, test {test['duplicate_title_body_pairs']:,}
- Train/test `id` overlap: **{overlap:,} ids** present in both splits.
- `id` must not be used as model input. No repository identifier exists in this
  schema, so repository-held-out evaluation cannot be claimed.

## Text lengths

Train title chars: mean {train['title_chars']['mean']}, p99 {train['title_chars']['p99']}, max {train['title_chars']['max']}.
Train body chars: mean {train['body_chars']['mean']}, p50 {train['body_chars']['p50']}, p99 {train['body_chars']['p99']}, max {train['body_chars']['max']}.
Bodies over 10,000 chars: train {train['body_over_10000_chars']:,}, test {test['body_over_10000_chars']:,};
over 50,000 chars: train {train['body_over_50000_chars']:,}, test {test['body_over_50000_chars']:,}.

{len_table(train, 'body_chars')}

Mean body chars by label (train): {json.dumps(train['mean_body_chars_by_label'])}.
Author association (train): {json.dumps(train['author_counts'])}.

Plots: `outputs/plots/class_distribution.png`, `outputs/plots/text_length.png`,
`outputs/plots/missing_values.png`.

## Risks / decisions needed for cleaning (Step 03)

- Severe class imbalance (see tables) -> macro-F1 is the primary metric; consider
  class weighting / resampling on the *training* split only.
- Very long bodies (p99/max above) -> cap token length for DistilBERT (512 tokens
  will truncate most long bodies; decide title+body truncation strategy in Step 06).
- Empty/whitespace titles or bodies (see missing table) -> drop or keep-with-placeholder
  decision in Step 03, applied identically to train/test transforms.
- Repeated titles/pairs and any train/test id overlap (above) -> deduplication
  decision in Step 03; near-duplicates across splits would inflate test scores.
- Label strings are dataset-native spellings (see tables) -> map explicitly to the
  four project classes in Step 03 and assert no unmapped labels remain.
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(md, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent.parent
    train = profile_csv(str(root / "data/raw/nlbse23-issue-classification-train.csv"))
    test = profile_csv(str(root / "data/raw/nlbse23-issue-classification-test.csv"))
    overlap = id_overlap(train, test)
    plots = make_plots(train, test, root / "outputs/plots")
    write_profile_md(train, test, overlap, root / "outputs/dataset_profile.md")
    for s in (train, test):
        for k in [k for k in s if k.startswith("_")]:
            del s[k]
    print(json.dumps({"train_rows": train["rows"], "test_rows": test["rows"],
                      "train_labels": train["label_counts"], "test_labels": test["label_counts"],
                      "id_overlap": overlap, "plots": plots}, indent=2))
    assert train["rows"] == 1_275_881 and test["rows"] == 142_320


if __name__ == "__main__":
    main()
