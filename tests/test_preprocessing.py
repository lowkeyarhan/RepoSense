"""Unit tests for reposense/data/preprocessing.py — run: .venv/bin/python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reposense.data.preprocessing import LABEL_MAPPING, build_processed, build_text, clean_chunk, clean_field  # noqa: E402

TRAIN_ROWS = [
    # id, labels, title, body, author_association
    (1, "bug", "T-b1", "B-b1", "NONE"),
    (2, "bug", "T-b2", "B-b2", "NONE"),
    (3, "bug", "T-b3", "B-b3", "NONE"),
    (11, "feature", "T-f1", "B-f1", "NONE"),
    (12, "feature", "T-f2", "B-f2", "NONE"),
    (13, "feature", "T-f3", "B-f3", "NONE"),
    (21, "question", "T-q1", "B-q1", "NONE"),
    (22, "question", "T-q2", "B-q2", "NONE"),
    (23, "question", "T-q3", "B-q3", "NONE"),
    (31, "documentation", "T-d1", "B-d1", "NONE"),
    (32, "documentation", "T-d2", "B-d2", "NONE"),
    (33, "documentation", "T-d3", "B-d3", "NONE"),
    (1, "bug", "dup-id-title", "dup-id-body", "NONE"),          # dropped: duplicate id
    (41, "bug", "T-b1", "B-b1", "NONE"),                          # dropped: duplicate pair
    (99, "bug", "T-in-test", "B-in-test", "NONE"),                # dropped: id in test split
    (50, "bug", "", "", "NONE"),                                  # dropped: both empty
    (51, "feature", "T-only-title", "", "NONE"),                  # kept: empty body only
    (52, "question", "  padded\r\ntitle  ", "line1\rline2\r\n", "NONE"),  # kept, cleaned
]
TEST_ROWS = [
    (99, "bug", "T-test99", "B-test99", "NONE"),
    (101, "bug", "T-test101", "B-test101", "NONE"),
    (101, "bug", "T-test101-again", "B-test101-again", "NONE"),   # kept: no dedup in test
    (102, "bug", "", "", "NONE"),                                  # dropped: both empty
    (103, "feature", "T-test103", "B-test103", "NONE"),
]


def _write_csv(path, rows):
    pd.DataFrame(rows, columns=["id", "labels", "title", "body", "author_association"]).to_csv(path, index=False)


class TestCleaning(unittest.TestCase):
    def test_clean_field(self):
        self.assertEqual(clean_field(None), "")
        self.assertEqual(clean_field(float("nan")), "")
        self.assertEqual(clean_field("  a\r\nb\r "), "a\nb")
        self.assertNotEqual(clean_field(None), "nan")

    def test_build_text_format(self):
        self.assertEqual(build_text("T", "B"), "[TITLE] T [BODY] B")
        self.assertEqual(build_text("T", ""), "[TITLE] T [BODY] ")

    def test_label_mapping(self):
        self.assertEqual(LABEL_MAPPING, {"bug": 0, "feature": 1, "question": 2, "documentation": 3})

    def test_unmapped_label_raises(self):
        df = pd.DataFrame([{"id": "1", "labels": "spam", "title": "t", "body": "b", "author_association": ""}])
        with self.assertRaises(ValueError):
            clean_chunk(df)


class TestBuild(unittest.TestCase):
    def _build(self, root: Path):
        raw_train, raw_test = root / "train.csv", root / "test.csv"
        _write_csv(raw_train, TRAIN_ROWS)
        _write_csv(raw_test, TEST_ROWS)
        return build_processed(str(raw_train), str(raw_test), str(root / "out"),
                               validation_fraction=0.25, seed=42, sample_size=4)

    def test_end_to_end_and_determinism(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            s1 = self._build(Path(d1))
            _ = self._build(Path(d2))
            tr = pd.read_parquet(Path(d1) / "out/train_clean.parquet")
            va = pd.read_parquet(Path(d1) / "out/validation.parquet")
            te = pd.read_parquet(Path(d1) / "out/test_clean.parquet")

            self.assertEqual(s1["train"]["dropped_duplicate_id"], 1)
            self.assertEqual(s1["train"]["dropped_duplicate_pair"], 1)
            self.assertEqual(s1["train"]["dropped_test_id_overlap"], 1)
            self.assertEqual(s1["train"]["dropped_both_empty"], 1)
            self.assertEqual(len(tr) + len(va), 14)
            self.assertEqual(len(te), 4)
            self.assertEqual(s1["sample_rows"], 4)

            # leakage: test-only id never in train; dup id kept in official test
            self.assertNotIn(99, set(tr["id"]) | set(va["id"]))
            self.assertEqual(int((te["id"] == 101).sum()), 2)

            # stratified, disjoint split
            self.assertFalse(set(tr["id"]) & set(va["id"]))
            self.assertGreaterEqual(va["label_id"].nunique(), 3)

            # cleaning applied; no literal "nan" introduced for missing body
            row51 = pd.concat([tr, va]).set_index("id").loc[51]
            self.assertEqual(row51["text"], "[TITLE] T-only-title [BODY] ")
            row52 = pd.concat([tr, va]).set_index("id").loc[52]
            self.assertEqual(row52["title"], "padded\ntitle")
            self.assertEqual(row52["body"], "line1\nline2")
            self.assertFalse(pd.concat([tr, va, te])["text"].str.contains(r"\bnan\b").any())

            # label mapping file consistent everywhere
            mapping = json.loads((Path(d1) / "out/label_mapping.json").read_text())["label_mapping"]
            self.assertEqual(mapping, LABEL_MAPPING)
            for df in (tr, va, te):
                self.assertTrue((df["label"].map(mapping) == df["label_id"]).all())

            # determinism: second build identical (order-insensitive)
            for name in ("train_clean", "validation", "test_clean"):
                a = pd.read_parquet(Path(d1) / f"out/{name}.parquet").sort_values(list(pd.read_parquet(Path(d1) / f"out/{name}.parquet").columns[:2])).reset_index(drop=True)
                b = pd.read_parquet(Path(d2) / f"out/{name}.parquet").sort_values(list(a.columns[:2])).reset_index(drop=True)
                pd.testing.assert_frame_equal(a, b)


if __name__ == "__main__":
    unittest.main()
