import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer



# load data
def load_data(file_path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    return pd.read_csv(file_path)



# validate data
logger = logging.getLogger(__name__)

def validate_data(
    df: pd.DataFrame,
    target: str = "shares"
) -> None:
    """Validate the dataset before preprocessing.

    Raises:
        ValueError: If the dataset is empty, the target
            is missing, or the target is not numeric.
    """
    if df.empty:
        raise ValueError("Dataset is empty.")

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"Target '{target}' must be numeric.")

    logger.info("Dataset shape: %s", df.shape)
    logger.info("Data types:\n%s", df.dtypes)
    logger.info("Missing values:\n%s", df.isna().sum())
    logger.info("Duplicate rows: %s", df.duplicated().sum())

    logger.info("Data validation completed.")



# clean data ==
# A: remove all null values of hrefs and self_shares
# B: impute 'unknown' for null values of data_channel
def clean_data(
    df: pd.DataFrame,
    target: str = "shares"
) -> pd.DataFrame:
    """Clean data according to decisions established during EDA."""

    df = df.copy()
    initial_rows = len(df)

    href_cols = [
        "num_hrefs",
        "num_self_hrefs",
        "self_reference_min_shares",
        "self_reference_max_shares",
        "self_reference_avg_shares"
    ]

    # Remove duplicate observations
    df = df.drop_duplicates()

    # Remove rows with missing target or hyperlink-related values
    df = df.dropna(subset=[target] + href_cols)

    # Impute missing data channels
    missing_channels = df["data_channel"].isna().sum()
    df["data_channel"] = df["data_channel"].fillna("Unknown")

    logger.info("Missing channels imputed: %s", missing_channels)
    logger.info("Rows removed: %s", initial_rows - len(df))
    logger.info("Cleaned dataset shape: %s", df.shape)

    return df



# feature engineering (possible inputs saved in config.yaml)
def engineer_features(
    df: pd.DataFrame,
    features: list[str] | None = None
) -> pd.DataFrame:
    """Generate selected engineered features based on EDA findings.

    Args:
        df: Cleaned input DataFrame.
        features: Optional engineered features to generate.

    Returns:
        DataFrame containing the engineered features.
    """
    df = df.copy()
    features = features if features is not None else []

    # Default feature transformation
    df["n_tokens_content"] = np.log1p(df["n_tokens_content"])

    # Optional engineered features
    if "keyword_jackpot_premium" in features:
        df["keyword_jackpot_premium"] = np.log1p(
            df["kw_max_avg"] - df["kw_avg_avg"]
        )

    if "self_reference_jackpot_premium" in features:
        df["self_reference_jackpot_premium"] = np.log1p(
            df["self_reference_max_shares"]
            - df["self_reference_avg_shares"]
        )

    if "self_reference_has_premium" in features:
        df["self_reference_has_premium"] = (
            df["self_reference_max_shares"]
            > df["self_reference_avg_shares"]
        ).astype(int)

    logger.info("Optional engineered features: %s", features)
    logger.info("Feature engineering completed.")

    return df




def select_features(
    df: pd.DataFrame,
    features: list[str],
    target: str = "shares"
) -> pd.DataFrame:
    """Select the required predictors and target variable.

    Args:
        df: Input DataFrame.
        features: List of predictors to retain.
        target: Target variable.

    Returns:
        DataFrame containing the selected columns.

    Raises:
        ValueError: If required columns are missing.
    """
    if target in features:
        raise ValueError("Target cannot be included as a predictor.")

    selected_cols = features + [target]

    missing_cols = [
        col for col in selected_cols if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    df = df[selected_cols].copy()

    logger.info("Selected predictors: %s", features)
    logger.info("Number of predictors: %s", len(features))
    logger.info("Dataset shape: %s", df.shape)

    return df



# test_size & random state values stored in config.yaml
def split_data(
    df: pd.DataFrame,
    target: str = "shares",
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the dataset into training and testing sets.

    Args:
        df: Cleaned dataset containing predictors and target.
        target: Target column name.
        test_size: Proportion reserved for testing.
        random_state: Seed for reproducible splitting.

    Returns:
        X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    logger.info("Random state: %s", random_state)
    logger.info("Training set shape: %s", X_train.shape)
    logger.info("Testing set shape: %s", X_test.shape)

    return X_train, X_test, y_train, y_test




def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    binary_features: list[str] | None = None
) -> ColumnTransformer:
    """Build a reusable preprocessing pipeline.

    Args:
        numerical_features: Numerical predictors to standardise.
        categorical_features: Categorical predictors to encode.
        binary_features: Binary predictors to retain unchanged.

    Returns:
        An unfitted ColumnTransformer.
    """
    binary_features = binary_features or []

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
            ("binary", "passthrough", binary_features)
        ],
        remainder="drop"
    )

    logger.info("Preprocessor successfully constructed.")

    return preprocessor
