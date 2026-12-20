"""Leak-free feature engineering and scikit-learn preprocessing pipeline.

Explicitly excludes identifiers, target encodings, and pipeline audit columns.
All stateful transformations (scaling, one-hot encoding) live inside a
``ColumnTransformer`` fitted strictly on training data.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "churn_flag"

EXCLUDED_COLUMNS: tuple[str, ...] = (
    "customer_id",
    "churn_label",
    "churned",
    "churn_flag",
    "total_charges_was_blank",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure_months",
    "monthly_charges",
    "total_charges",
)

BOOLEAN_FEATURES: tuple[str, ...] = (
    "is_senior_citizen",
    "has_partner",
    "has_dependents",
    "paperless_billing",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract_type",
    "payment_method",
)

ALL_INPUT_FEATURES: tuple[str, ...] = (
    NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
)


def prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean model input DataFrame containing only allowed features.

    Raises ``ValueError`` if any required input feature is missing.
    Explicitly drops excluded identifier, target, and audit columns.
    """
    missing = [col for col in ALL_INPUT_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required model input features: {missing}")

    X = df.loc[:, list(ALL_INPUT_FEATURES)].copy()

    # Defense-in-depth assertion against accidental leakage
    leaked = [col for col in EXCLUDED_COLUMNS if col in X.columns]
    if leaked:
        raise RuntimeError(f"Excluded column(s) leaked into feature matrix: {leaked}")

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="raise").astype("float64")

    for col in BOOLEAN_FEATURES:
        if X[col].dtype == bool:
            X[col] = X[col].astype("float64")
        else:
            X[col] = (
                X[col]
                .map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
                .astype("float64")
            )

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object")

    if X.isna().any().any():
        bad_cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Unexpected null values in model input features: {bad_cols}")

    return X


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` where ``y`` is the binary integer ``churn_flag`` target."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    X = prepare_feature_matrix(df)
    y = df[TARGET_COLUMN].astype("int64").copy()

    if not set(y.unique().tolist()).issubset({0, 1}):
        raise ValueError(f"Target column '{TARGET_COLUMN}' must contain only 0 and 1.")

    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create an unfitted ``ColumnTransformer`` for numeric, binary, and categorical inputs."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            ("bin", "passthrough", list(BOOLEAN_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_transformed_feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean transformed feature names from a fitted ``ColumnTransformer``."""
    return [str(name) for name in fitted_preprocessor.get_feature_names_out()]
