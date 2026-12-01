"""Small synthetic regression tests; no project data or XGBoost required."""
import unittest
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from src.model_evaluation import log_regression_metrics, cross_validate_model, summarise_cv_results
from src.model_training import get_dummy_models


class ViabilityTests(unittest.TestCase):
    def test_perfect_log_predictions(self):
        m = log_regression_metrics([1, 5, 100], [1, 5, 100])
        self.assertAlmostEqual(m["log_r2"], 1)
        self.assertAlmostEqual(m["log_rmse"], 0)

    def test_invalid_log_domain_is_not_silently_clipped(self):
        m = log_regression_metrics([1, 5, 100], [-2, 5, 100])
        self.assertTrue(np.isnan(m["log_r2"]))
        self.assertAlmostEqual(m["log_invalid_rate"], 1/3)
        self.assertAlmostEqual(m["negative_prediction_rate"], 1/3)

    def test_dummy_fit_uses_only_fold_training_rows(self):
        X = pd.DataFrame({"x": range(10)})
        y = pd.Series(np.arange(10, dtype=float))
        for name, estimator in get_dummy_models().items():
            folds, pred = cross_validate_model(Pipeline([("model", estimator)]), X, y,
                                               n_splits=5, include_log_metrics=True)
            self.assertEqual(len(pred), len(y))
            self.assertTrue(pred.row_index.is_unique)
            for _, p in pred.groupby("fold"):
                train_y = y.drop(p.row_index)
                expected = train_y.mean() if name == "dummy_mean" else train_y.median()
                np.testing.assert_allclose(p.predicted, expected)
            self.assertIn("val_log_r2_mean", summarise_cv_results(folds))

    def test_original_cv_interface_unchanged(self):
        X = pd.DataFrame({"x": range(10)})
        y = pd.Series(np.arange(10, dtype=float))
        folds, _ = cross_validate_model(Pipeline([("model", DummyRegressor())]), X, y)
        self.assertNotIn("val_log_r2", folds.columns)
        self.assertIn("val_rmse_mean", summarise_cv_results(folds))


if __name__ == "__main__":
    unittest.main()
