from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "4.modeling"))
sys.path.insert(0, str(SRC_DIR / "6.evaluation"))

import evaluate_all_sectors as eval_all
import evaluation_data_prep as eval_prep
import splitters


class FinancialPipelineTests(unittest.TestCase):
    def test_temporal_split_enforces_strict_non_overlapping_years(self) -> None:
        df = pd.DataFrame(
            {
                "WeekEndingFriday": [
                    "2021-01-08",
                    "2024-12-27",
                    "2025-01-03",
                    "2025-12-26",
                    "2026-01-02",
                    "2026-03-27",
                ],
                "Ticker": ["AAPL"] * 6,
                "AdjClosePrice_t+1_Up": [1, 0, 1, 1, 0, 1],
                "ret_1w": [0.01, -0.02, 0.03, 0.01, -0.01, 0.02],
            }
        )

        train_df, val_df, test_df = splitters.split_temporal_dataframes(df)

        self.assertEqual(len(train_df), 2)
        self.assertEqual(len(val_df), 2)
        self.assertEqual(len(test_df), 2)
        self.assertLess(train_df["WeekEndingFriday"].max(), val_df["WeekEndingFriday"].min())
        self.assertLess(val_df["WeekEndingFriday"].max(), test_df["WeekEndingFriday"].min())

    def test_build_feature_dataframe_excludes_target_and_leakage_columns(self) -> None:
        df = pd.DataFrame(
            {
                "WeekEndingFriday": ["2026-01-02"],
                "Ticker": ["AAPL"],
                "AdjClosePrice_t+1": [260.0],
                "AdjClosePrice_t+1_Up": [1],
                "EMO_joy_mean": [0.2],
                "TEXTBLOB_polarity": [0.1],
                "FinBERT_positive": [0.65],
                "PE_Ratio": [28.5],
            }
        )

        X = eval_prep.build_feature_dataframe(df)

        self.assertEqual(list(X.columns), ["FinBERT_positive", "PE_Ratio"])
        self.assertNotIn("AdjClosePrice_t+1", X.columns)
        self.assertNotIn("AdjClosePrice_t+1_Up", X.columns)
        self.assertNotIn("EMO_joy_mean", X.columns)
        self.assertNotIn("TEXTBLOB_polarity", X.columns)

    def test_select_best_model_strictly_uses_validation_not_test(self) -> None:
        ranking = [
            {"model": "null_model", "validation_accuracy": None, "test_accuracy": 0.90},
            {"model": "random_forest", "validation_accuracy": 0.54, "test_accuracy": 0.72},
            {"model": "neural_network", "validation_accuracy": 0.61, "test_accuracy": 0.55},
        ]

        selected = eval_all.select_best_model_entry(ranking, selection_metric="validation_accuracy")

        self.assertEqual(selected["model"], "neural_network")

    def test_confidence_interval_bounds_are_valid(self) -> None:
        low, high = eval_all.wilson_or_normal_ci_95(0.55, 100)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)
        self.assertAlmostEqual((low + high) / 2.0, 0.55, places=6)

    def test_all_eleven_sector_comparisons_load_cleanly(self) -> None:
        matrix_df = eval_all.load_all_model_comparisons()
        summary_df = eval_all.build_validation_selected_summary(matrix_df)

        self.assertEqual(summary_df["sector"].nunique(), 11)
        self.assertEqual(int(summary_df["n_test"].sum()), 870)
        self.assertTrue(summary_df["validation_accuracy"].notna().all())


if __name__ == "__main__":
    unittest.main()
