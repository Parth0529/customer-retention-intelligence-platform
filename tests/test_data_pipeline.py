"""Automated unit tests for the Telco Customer Churn data pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from retention.config import DEFAULT_RAW_DATA_PATH
from retention.data_pipeline import (
    clean_telco_data,
    compute_sha256,
    load_raw_data,
    run_pipeline,
    validate_raw_schema,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    if not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip(f"Raw dataset not present at {DEFAULT_RAW_DATA_PATH}")
    return load_raw_data(DEFAULT_RAW_DATA_PATH)


def test_raw_dataset_shape_and_schema(raw_df: pd.DataFrame) -> None:
    assert raw_df.shape == (7043, 21)
    validate_raw_schema(raw_df)


def test_clean_telco_data_outputs_and_imputation(raw_df: pd.DataFrame) -> None:
    cleaned_df, report = clean_telco_data(raw_df)

    assert cleaned_df.shape == (7043, 24)
    assert int(cleaned_df.isna().sum().sum()) == 0
    assert int(cleaned_df["customer_id"].duplicated().sum()) == 0

    # Verify the 11 blank TotalCharges rows are flagged and strictly tenure == 0
    imputed = cleaned_df[cleaned_df["total_charges_was_blank"]]
    assert len(imputed) == 11
    assert set(imputed["tenure_months"].unique().tolist()) == {0}
    assert set(imputed["total_charges"].unique().tolist()) == {0.0}
    assert set(imputed["churn_label"].unique().tolist()) == {"No"}

    # Verify consistent target encoding
    assert int((cleaned_df["churn_label"] == "Yes").sum()) == 1869
    assert int((cleaned_df["churn_label"] == "No").sum()) == 5174
    assert int(cleaned_df["churn_flag"].sum()) == 1869
    assert int(cleaned_df["churned"].sum()) == 1869
    assert (cleaned_df["churned"] == (cleaned_df["churn_flag"] == 1)).all()

    # Verify quality report reconciles
    assert report["raw_shape"] == {"rows": 7043, "columns": 21}
    assert report["cleaned_shape"] == {"rows": 7043, "columns": 24}
    assert report["cleaned_null_total"] == 0
    assert report["total_charges_cleaning"]["blank_or_whitespace_count"] == 11
    assert report["target_distribution"]["churn_rate_pct"] == 26.54


def test_run_pipeline_preserves_raw_file(tmp_path: Path) -> None:
    if not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip(f"Raw dataset not present at {DEFAULT_RAW_DATA_PATH}")

    sha_before = compute_sha256(DEFAULT_RAW_DATA_PATH)
    out_csv = tmp_path / "cleaned.csv"
    out_report = tmp_path / "report.json"

    cleaned_df, _ = run_pipeline(
        raw_path=DEFAULT_RAW_DATA_PATH,
        output_path=out_csv,
        report_path=out_report,
    )

    assert out_csv.exists()
    assert out_report.exists()
    assert compute_sha256(DEFAULT_RAW_DATA_PATH) == sha_before
    assert pd.read_csv(out_csv).shape == cleaned_df.shape


def test_validate_rejects_missing_column(raw_df: pd.DataFrame) -> None:
    bad = raw_df.drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_raw_schema(bad)


def test_validate_rejects_duplicate_customer_id(raw_df: pd.DataFrame) -> None:
    bad = raw_df.head(10).copy()
    bad.iloc[1, bad.columns.get_loc("customerID")] = bad.iloc[0, bad.columns.get_loc("customerID")]
    with pytest.raises(ValueError, match="duplicate customerID"):
        validate_raw_schema(bad)


def test_validate_rejects_invalid_category(raw_df: pd.DataFrame) -> None:
    bad = raw_df.head(10).copy()
    bad.iloc[0, bad.columns.get_loc("Contract")] = "Five year"
    with pytest.raises(ValueError, match="unexpected values"):
        validate_raw_schema(bad)


def test_validate_rejects_service_mismatch(raw_df: pd.DataFrame) -> None:
    bad = raw_df.head(10).copy()
    bad.iloc[0, bad.columns.get_loc("PhoneService")] = "No"
    bad.iloc[0, bad.columns.get_loc("MultipleLines")] = "Yes"
    with pytest.raises(ValueError, match="PhoneService/MultipleLines"):
        validate_raw_schema(bad)


def test_clean_rejects_blank_total_charges_with_positive_tenure(raw_df: pd.DataFrame) -> None:
    bad = raw_df.head(10).copy()
    bad.iloc[0, bad.columns.get_loc("tenure")] = 5
    bad.iloc[0, bad.columns.get_loc("TotalCharges")] = " "
    with pytest.raises(ValueError, match="tenure > 0"):
        clean_telco_data(bad)
