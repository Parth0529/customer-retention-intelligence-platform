"""Automated tests for Phase 4 features, anti-leakage, inference, artifacts, and predictions DB."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy import Engine, text

from retention.config import DEFAULT_CLEANED_DATA_PATH, get_database_url
from retention.db import get_engine, initialize_predictions_schema, load_predictions
from retention.features import (
    ALL_INPUT_FEATURES,
    EXCLUDED_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    get_transformed_feature_names,
    prepare_feature_matrix,
    split_features_and_target,
)
from retention.predict import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    load_model_artifact,
    predict_churn,
    validate_threshold,
)
from retention.train import PREDICTIONS_CSV_PATH, SPLIT_IDS_PATH, evaluate_thresholds


@pytest.fixture(scope="module")
def cleaned_df() -> pd.DataFrame:
    if not DEFAULT_CLEANED_DATA_PATH.exists():
        pytest.skip(f"Cleaned dataset not present at {DEFAULT_CLEANED_DATA_PATH}")
    return pd.read_csv(DEFAULT_CLEANED_DATA_PATH)


def test_excluded_columns_never_enter_feature_matrix(cleaned_df: pd.DataFrame) -> None:
    X, y = split_features_and_target(cleaned_df)
    assert list(X.columns) == list(ALL_INPUT_FEATURES)
    for col in EXCLUDED_COLUMNS:
        assert col not in X.columns
    assert set(y.unique().tolist()) == {0, 1}
    assert len(y) == len(cleaned_df)


def test_preprocessor_handles_unseen_categories_and_fits_on_train_only(
    cleaned_df: pd.DataFrame,
) -> None:
    X, _ = split_features_and_target(cleaned_df)
    X_train = X.iloc[:4000].copy()
    X_test = X.iloc[4000:4050].copy()
    X_test.iloc[0, X_test.columns.get_loc("contract_type")] = "Five year"
    X_test.iloc[1, X_test.columns.get_loc("payment_method")] = "Crypto transfer"

    pre = build_preprocessor()
    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)

    assert np.all(np.isfinite(Xt_train))
    assert np.all(np.isfinite(Xt_test))
    assert Xt_test.shape[1] == Xt_train.shape[1]

    # Verify scaler mean matches training slice only (not full dataset)
    num_scaler = pre.named_transformers_["num"]
    for idx, col in enumerate(NUMERIC_FEATURES):
        assert np.isclose(num_scaler.mean_[idx], X_train[col].mean(), atol=1e-9)

    names = get_transformed_feature_names(pre)
    assert len(names) == Xt_train.shape[1]
    for col in EXCLUDED_COLUMNS:
        assert not any(col in n for n in names)


def test_validate_threshold_rejects_out_of_range() -> None:
    assert validate_threshold(0.0) == 0.0
    assert validate_threshold(0.5) == 0.5
    assert validate_threshold(1.0) == 1.0
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        validate_threshold(-0.01)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        validate_threshold(1.01)


def test_evaluate_thresholds_outputs_finite_metrics() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    y_prob = rng.uniform(0.0, 1.0, size=200)
    df = evaluate_thresholds(y_true, y_prob, avg_churned_monthly_charges_train=75.0)
    assert {"threshold", "precision", "recall", "f1", "illustrative_net_benefit_usd"}.issubset(
        df.columns
    )
    assert len(df) == 81
    assert np.all(np.isfinite(df["illustrative_net_benefit_usd"]))


def test_saved_model_artifact_loads_and_scores_safely(cleaned_df: pd.DataFrame) -> None:
    if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_METADATA_PATH.exists():
        pytest.skip("Saved model artifacts not present yet.")

    pipeline, metadata = load_model_artifact()
    assert metadata["model_version"]
    assert 0.0 <= metadata["selected_threshold"] <= 1.0

    # Score sample including unseen categorical value
    sample = cleaned_df.head(100).copy()
    sample.iloc[0, sample.columns.get_loc("internet_service")] = "Satellite"
    # Confirm excluded columns are ignored safely during inference
    scored_low = predict_churn(pipeline, sample, threshold=0.20)
    scored_high = predict_churn(pipeline, sample, threshold=0.80)

    probs = scored_low["predicted_probability"]
    assert np.all(np.isfinite(probs))
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    assert set(scored_low["predicted_churn"].unique().tolist()).issubset({0, 1})
    assert int(scored_high["predicted_churn"].sum()) <= int(scored_low["predicted_churn"].sum())
    assert list(scored_low["customer_id"]) == list(sample["customer_id"])

    # Verify prepare_feature_matrix rejects missing required column
    with pytest.raises(ValueError, match="Missing required model input features"):
        prepare_feature_matrix(sample.drop(columns=["contract_type"]))


def test_split_ids_are_disjoint_and_complete(cleaned_df: pd.DataFrame) -> None:
    if not SPLIT_IDS_PATH.exists():
        pytest.skip("split_ids.json not present yet.")

    split_data = json.loads(SPLIT_IDS_PATH.read_text(encoding="utf-8"))
    train_ids = set(split_data["train_customer_ids"])
    test_ids = set(split_data["test_customer_ids"])
    all_ids = set(cleaned_df["customer_id"].astype(str))

    assert len(train_ids & test_ids) == 0
    assert (train_ids | test_ids) == all_ids
    assert len(train_ids) == split_data["train_count"]
    assert len(test_ids) == split_data["test_count"]


@pytest.fixture(scope="module")
def db_engine() -> Engine:
    try:
        url = get_database_url()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    engine = get_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except sa.exc.OperationalError:
        engine.dispose()
        pytest.skip("PostgreSQL database is not reachable from this environment.")

    yield engine
    engine.dispose()


@pytest.mark.integration
def test_churn_predictions_table_idempotent_and_valid(db_engine: Engine) -> None:
    if not PREDICTIONS_CSV_PATH.exists():
        pytest.skip("Predictions CSV not present yet.")

    preds_df = pd.read_csv(PREDICTIONS_CSV_PATH)
    initialize_predictions_schema(db_engine)
    c1 = load_predictions(db_engine, preds_df)
    c2 = load_predictions(db_engine, preds_df)

    assert c1 == c2
    assert c1["total"] == len(preds_df)
    assert c1.get("train_oof", 0) + c1.get("test_holdout", 0) == len(preds_df)

    with db_engine.connect() as conn:
        bad_probs = conn.execute(
            text(
                """
                SELECT COUNT(*) FROM churn_predictions
                WHERE predicted_probability < 0 OR predicted_probability > 1
                """
            )
        ).scalar_one()
        assert int(bad_probs) == 0
