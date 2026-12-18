"""Unit tests for reposense/evaluation/comparison.py — run: .venv/bin/python -m unittest tests.test_score_comparison -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reposense.evaluation.score_comparison import score_predictions  # noqa: E402


class TestScorePredictions(unittest.TestCase):
    def test_perfect_and_invalid_penalized(self):
        y_true = [0, 1, 2, 3, 0, 1]
        scores = score_predictions(y_true, {
            "perfect_ids": [0, 1, 2, 3, 0, 1],
            "perfect_names": ["bug", "feature", "question", "documentation", "bug", "feature"],
            "with_invalid": [0, 1, 2, 3, 0, None],
        })
        self.assertEqual(scores["perfect_ids"]["macro_f1"], 1.0)
        self.assertEqual(scores["perfect_names"]["macro_f1"], 1.0)
        self.assertEqual(scores["with_invalid"]["invalid_count"], 1)
        self.assertEqual(scores["with_invalid"]["invalid_rate"], round(1 / 6, 4))
        self.assertLess(scores["with_invalid"]["macro_f1"], 1.0)
        self.assertLess(scores["with_invalid"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
