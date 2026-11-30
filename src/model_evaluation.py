"""Module for model evaluation, comparison and diagnostics."""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Pipeline
from sklearn.pipeline import Pipeline

# Cross-validation
from sklearn.model_selection import KFold, cross_validate

# Evaluation metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Model diagnostics
from sklearn.inspection import permutation_importance

logger = logging.getLogger(__name__)




def cross_validate_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42
) -> dict[str, float]:
    """Evaluate the selected model using K-fold cross-validation.

    Args:
        pipeline: Pipeline containing preprocessing and the selected model.
        X_train: Training features.
        y_train: Training target.
        n_splits: Number of cross-validation folds.
        random_state: Seed for reproducible splitting.

    Returns:
        Dictionary containing mean and standard deviation
        of evaluation metrics across folds.
    """
    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2"
    }

    logger.info("Cross-validation started: %s folds", n_splits)

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    results = {
        "rmse_mean": -scores["test_rmse"].mean(),
        "rmse_std": scores["test_rmse"].std(),
        "mae_mean": -scores["test_mae"].mean(),
        "mae_std": scores["test_mae"].std(),
        "r2_mean": scores["test_r2"].mean(),
        "r2_std": scores["test_r2"].std()
    }

    logger.info("Cross-validation results: %s", results)

    return results




def evaluate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series
) -> dict[str, float]:
    """Evaluate the performance of the selected trained model.

    Args:
        pipeline: Fitted pipeline containing the selected model
            and preprocessing components.
        X: Features of the evaluation dataset.
        y: Actual target values of the evaluation dataset.

    Returns:
        Dictionary containing the calculated performance metrics.
    """
    logger.info("Model evaluation started.")
    logger.info("Evaluation dataset shape: %s", X.shape)

    y_pred = pipeline.predict(X)

    results = {
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "mae": float(mean_absolute_error(y, y_pred)),
        "r2": float(r2_score(y, y_pred))
    }

    logger.info("Evaluation results: %s", results)

    return results