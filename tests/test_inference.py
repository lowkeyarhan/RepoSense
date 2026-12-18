"""Tests for reposense.inference.pipeline — run: .venv/bin/python -m unittest tests.test_inference -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reposense.inference.pipeline import CLASSICAL_FILES, load_classical, predict_label  # noqa: E402

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts" / "models" / "classical"


@unittest.skipUnless((ARTIFACTS / "dummy_baseline.joblib").exists(), "classical artifacts not present")
class TestInference(unittest.TestCase):
    def test_dummy_predicts_majority_label(self):
        model = load_classical("dummy")
        self.assertEqual(predict_label(model, "anything", "some body"), "bug")

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            load_classical("nope")

    def test_all_classical_files_registered(self):
        self.assertEqual(set(CLASSICAL_FILES), {"dummy", "tfidf_logreg", "tfidf_linearsvc"})


if __name__ == "__main__":
    unittest.main()
