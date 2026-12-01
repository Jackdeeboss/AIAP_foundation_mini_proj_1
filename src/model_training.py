"""Module for model training, evaluation, tuning and persistence."""

import logging
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

# Pipeline and preprocessing
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

# Baseline models
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

# Advanced models
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

# Cross-validation and hyperparameter tuning
from sklearn.model_selection import (
    KFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)

# Evaluation metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

logger = logging.getLogger(__name__)




def build_pipeline(
    preprocessor: ColumnTransformer,
    model: BaseEstimator,
    log_target: bool = True
) -> Pipeline:
    """Construct an end-to-end regression pipeline.

    Args:
        preprocessor: Unfitted preprocessing transformer.
        model: Regression estimator.
        log_target: Whether to log-transform the target variable.

    Returns:
        An unfitted sklearn Pipeline.
    """
    if log_target:
        model = TransformedTargetRegressor(
            regressor=model,
            func=np.log1p,
            inverse_func=np.expm1
        )

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", clone(model))
    ])

    logger.info("Pipeline constructed successfully.")
    logger.info("Log target transformation: %s", log_target)

    return pipeline



# regression model in comments is just an example, function is model agnostic
def train_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """Train a regression pipeline on the training dataset.

    Args:
        pipeline: Unfitted regression pipeline.
        X_train: Training predictors.
        y_train: Training target.

    Returns:
        Fitted regression pipeline.
    """
    logger.info("Model training started.")
    logger.info("Training dataset shape: %s", X_train.shape)

    pipeline.fit(X_train, y_train)

    logger.info("Model training completed.")

    return pipeline

def get_baseline_models(model_config: dict) -> dict[str, BaseEstimator]:
    """Construct fresh regression estimators from a frozen configuration."""
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor

    classes = {
        "linear": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "xgboost": XGBRegressor,
    }
    unknown = set(model_config) - set(classes)
    if unknown:
        raise ValueError(f"Unknown model names: {sorted(unknown)}")
    return {name: classes[name](**params) for name, params in model_config.items()}


def get_dummy_models() -> dict[str, BaseEstimator]:
    """Raw-target constant references; fit independently within each fold."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "dummy_median": DummyRegressor(strategy="median"),
    }
