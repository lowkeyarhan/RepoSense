"""Tests for reposense.data.data_loader — run: .venv/bin/python -m unittest tests.test_data_loader -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reposense.data import data_loader  # noqa: E402


class TestDataLoader(unittest.TestCase):
    def test_split_files_cover_all_splits(self):
        self.assertEqual(set(data_loader.SPLIT_FILES), {"train", "validation", "test", "sample"})

    def test_unknown_split_raises(self):
        with self.assertRaises(ValueError):
            data_loader.load_split("nope")

    def test_label_mapping_file(self):
        mapping = data_loader.label_mapping()
        self.assertEqual(mapping, {"bug": 0, "feature": 1, "question": 2, "documentation": 3})

    @unittest.skipUnless((data_loader.PROCESSED / "sample_train_20k.parquet").exists(),
                          "processed parquets are git-ignored/absent on this machine")
    def test_load_sample_shape(self):
        df = data_loader.load_split("sample")
        self.assertEqual(len(df), 20_000)
        self.assertIn("text", df.columns)


if __name__ == "__main__":
    unittest.main()
