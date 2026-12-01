"""Model evaluation, comparison and diagnostics."""

import logging
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def regression_metrics(y, predicted) -> dict[str, float]:
    """Evaluate predictions on the original target scale."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
        "mae": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)),
    }


def cross_validate_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    shuffle: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fold metrics and one out-of-fold prediction per training row.

    Each fold fits a fresh clone, including preprocessing. The supplied
    pipeline remains unfitted. Folds are sequential to avoid nested
    parallelism with tree ensembles.
    """
    if not X_train.index.equals(y_train.index) or not X_train.index.is_unique:
        raise ValueError("Training predictors and target need aligned unique indices.")
    cv = KFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    folds, predictions = [], []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train), 1):
        X_fit, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fit, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        estimator = clone(pipeline)
        start = perf_counter()
        estimator.fit(X_fit, y_fit)
        fit_time = perf_counter() - start
        train_pred = estimator.predict(X_fit)
        start = perf_counter()
        val_pred = estimator.predict(X_val)
        predict_time = perf_counter() - start
        row = {
            "fold": fold,
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            "fit_time_seconds": fit_time,
            "predict_time_seconds": predict_time,
        }
        for prefix, actual, pred in (
            ("train", y_fit, train_pred), ("val", y_val, val_pred)
        ):
            row.update({f"{prefix}_{k}": v for k, v in regression_metrics(actual, pred).items()})
        folds.append(row)
        predictions.append(pd.DataFrame({
            "row_index": X_val.index,
            "fold": fold,
            "actual": y_val.to_numpy(),
            "predicted": val_pred,
            "residual": y_val.to_numpy() - val_pred,
        }))
        logger.info("Fold %s: validation RMSE %.4f", fold, row["val_rmse"])
    return pd.DataFrame(folds), pd.concat(predictions, ignore_index=True)


def summarise_cv_results(fold_results: pd.DataFrame) -> dict[str, float]:
    """Summarise fold-level metrics (sample standard deviation, not a CI)."""
    summary = {}
    for metric in (
        "train_rmse", "val_rmse", "train_mae", "val_mae",
        "train_r2", "val_r2", "fit_time_seconds", "predict_time_seconds",
    ):
        summary[f"{metric}_mean"] = float(fold_results[metric].mean())
        summary[f"{metric}_std"] = float(fold_results[metric].std(ddof=1))
    summary["rmse_generalisation_gap"] = summary["val_rmse_mean"] - summary["train_rmse_mean"]
    return summary


def evaluate_model(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Evaluate a fitted pipeline; reserve test evaluation until selection."""
    return regression_metrics(y, pipeline.predict(X))
