"""Data ingestion, validation, cleaning, and quality-reporting pipeline.

Preserves the raw IBM Telco Customer Churn CSV unmodified, verifies the
zero-tenure invariant before imputing blank ``TotalCharges`` values, and emits
a cleaned CSV plus a reproducible JSON data quality report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from retention.config import (
    ALLOWED_CATEGORICAL_VALUES,
    DEFAULT_CLEANED_DATA_PATH,
    DEFAULT_QUALITY_REPORT_PATH,
    EXPECTED_RAW_COLUMNS,
    INTERNET_ADDON_COLUMNS,
    RAW_TO_CLEAN_COLUMN_MAP,
    get_raw_data_path,
)

LOGGER = logging.getLogger(__name__)
CUSTOMER_ID_PATTERN = r"^\d{4}-[A-Z]{5}$"
YES_NO_BOOL_COLUMNS = ("has_partner", "has_dependents", "paperless_billing")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read the raw CSV preserving ``TotalCharges`` as string for explicit validation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_csv(path, dtype={"customerID": "string", "TotalCharges": "string"})


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate required columns, unique IDs, domains, ranges, and cross-column rules."""
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in EXPECTED_RAW_COLUMNS]
    if extra_cols:
        raise ValueError(f"Unexpected columns detected: {extra_cols}")

    if df.empty:
        raise ValueError("Raw dataset contains zero rows.")

    # Customer ID checks
    ids = df["customerID"]
    if ids.isna().any() or (ids.astype(str).str.strip() == "").any():
        raise ValueError("Found null or blank customerID values.")
    if ids.duplicated().any():
        dup_count = int(ids.duplicated().sum())
        raise ValueError(f"Found {dup_count} duplicate customerID values.")
    invalid_ids = int((~ids.astype(str).str.match(CUSTOMER_ID_PATTERN)).sum())
    if invalid_ids > 0:
        raise ValueError(f"Found {invalid_ids} customerID values violating format ####-AAAAA.")

    # Categorical domain checks
    for col, allowed in ALLOWED_CATEGORICAL_VALUES.items():
        observed = set(df[col].dropna().unique().tolist())
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            raise ValueError(f"Column '{col}' contains {null_count} null values.")
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(f"Column '{col}' has unexpected values: {sorted(unexpected)}")

    # Numeric checks (tenure & MonthlyCharges)
    if df["tenure"].isna().any():
        raise ValueError("Column 'tenure' contains null values.")
    tenure_num = pd.to_numeric(df["tenure"], errors="raise")
    if (tenure_num < 0).any() or (tenure_num > 120).any():
        raise ValueError("Column 'tenure' contains values outside [0, 120].")
    if not (tenure_num % 1 == 0).all():
        raise ValueError("Column 'tenure' contains non-integer values.")

    if df["MonthlyCharges"].isna().any():
        raise ValueError("Column 'MonthlyCharges' contains null values.")
    monthly_num = pd.to_numeric(df["MonthlyCharges"], errors="raise")
    if (monthly_num < 0).any() or (monthly_num > 1000).any():
        raise ValueError("Column 'MonthlyCharges' contains values outside [0, 1000].")

    # Cross-column service consistency checks
    phone_mismatch = int(
        ((df["PhoneService"] == "No") != (df["MultipleLines"] == "No phone service")).sum()
    )
    if phone_mismatch > 0:
        raise ValueError(f"Found {phone_mismatch} inconsistent PhoneService/MultipleLines rows.")

    for addon in INTERNET_ADDON_COLUMNS:
        addon_mismatch = int(
            ((df["InternetService"] == "No") != (df[addon] == "No internet service")).sum()
        )
        if addon_mismatch > 0:
            raise ValueError(f"Found {addon_mismatch} inconsistent InternetService/{addon} rows.")


def clean_telco_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, type-coerce, and summarize the IBM Telco dataset."""
    validate_raw_schema(raw_df)

    df = raw_df.copy()
    exact_duplicates = int(df.duplicated().sum())
    duplicate_customer_ids = int(df["customerID"].duplicated().sum())

    # Trim string whitespace across object/string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # Inspect TotalCharges blanks / non-numeric entries explicitly
    tc_raw = df["TotalCharges"]
    tc_blank_mask = tc_raw.isna() | (tc_raw == "")
    tc_parsed = pd.to_numeric(tc_raw.mask(tc_blank_mask, pd.NA), errors="coerce")
    tc_unparseable_nonblank = int((~tc_blank_mask & tc_parsed.isna()).sum())
    if tc_unparseable_nonblank > 0:
        raise ValueError(
            f"Found {tc_unparseable_nonblank} non-blank TotalCharges values that are not numeric."
        )

    blank_count = int(tc_blank_mask.sum())
    blank_nonzero_tenure = int((tc_blank_mask & (df["tenure"] > 0)).sum())
    if blank_nonzero_tenure > 0:
        raise ValueError(
            f"Found {blank_nonzero_tenure} blank TotalCharges rows with tenure > 0; "
            "refusing to silently impute."
        )

    blank_tenure_values = sorted(df.loc[tc_blank_mask, "tenure"].unique().tolist())
    blank_churn_labels = df.loc[tc_blank_mask, "Churn"].value_counts().to_dict()

    # Verified invariant: all blank TotalCharges rows have tenure == 0 -> impute 0.0
    df["TotalCharges"] = tc_parsed.fillna(0.0).round(2).astype("float64")
    if (df["TotalCharges"] < 0).any():
        raise ValueError("Column 'TotalCharges' contains negative values.")

    # Track imputation transparently for auditability
    total_charges_was_blank = tc_blank_mask.astype(bool)

    # Rename to canonical snake_case
    df = df.rename(columns=RAW_TO_CLEAN_COLUMN_MAP)

    # Explicit data types & consistent target encoding
    df["customer_id"] = df["customer_id"].astype("string")
    df["tenure_months"] = df["tenure_months"].astype("int64")
    df["monthly_charges"] = df["monthly_charges"].round(2).astype("float64")
    df["is_senior_citizen"] = df["is_senior_citizen"].astype(int).astype(bool)
    for col in YES_NO_BOOL_COLUMNS:
        df[col] = df[col].map({"Yes": True, "No": False}).astype(bool)

    df["churned"] = df["churn_label"].map({"Yes": True, "No": False}).astype(bool)
    df["churn_flag"] = df["churn_label"].map({"Yes": 1, "No": 0}).astype("int64")
    df["total_charges_was_blank"] = total_charges_was_blank.values

    # Enforce deterministic column order
    ordered_columns = [
        "customer_id",
        "gender",
        "is_senior_citizen",
        "has_partner",
        "has_dependents",
        "tenure_months",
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
        "paperless_billing",
        "payment_method",
        "monthly_charges",
        "total_charges",
        "total_charges_was_blank",
        "churn_label",
        "churned",
        "churn_flag",
    ]
    cleaned_df = df[ordered_columns].copy()

    # Final null & invariant check
    post_nulls = int(cleaned_df.isna().sum().sum())
    if post_nulls > 0:
        raise ValueError(f"Cleaned dataset unexpectedly contains {post_nulls} null values.")

    churn_counts = cleaned_df["churn_label"].value_counts().to_dict()
    churned_count = int(cleaned_df["churn_flag"].sum())
    total_customers = int(len(cleaned_df))

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
        "cleaned_shape": {"rows": int(cleaned_df.shape[0]), "columns": int(cleaned_df.shape[1])},
        "duplicates": {
            "exact_duplicate_rows": exact_duplicates,
            "duplicate_customer_ids": duplicate_customer_ids,
        },
        "raw_pandas_nulls": {col: int(raw_df[col].isna().sum()) for col in raw_df.columns},
        "cleaned_null_total": post_nulls,
        "total_charges_cleaning": {
            "blank_or_whitespace_count": blank_count,
            "blank_rows_tenure_values": [int(v) for v in blank_tenure_values],
            "blank_rows_churn_counts": {str(k): int(v) for k, v in blank_churn_labels.items()},
            "non_numeric_non_blank_count": tc_unparseable_nonblank,
            "treatment": "Imputed to 0.00 after verifying tenure_months == 0 for every blank row.",
            "audit_column": "total_charges_was_blank",
        },
        "numeric_ranges_after_cleaning": {
            "tenure_months": {
                "min": int(cleaned_df["tenure_months"].min()),
                "max": int(cleaned_df["tenure_months"].max()),
            },
            "monthly_charges": {
                "min": round(float(cleaned_df["monthly_charges"].min()), 2),
                "max": round(float(cleaned_df["monthly_charges"].max()), 2),
                "mean": round(float(cleaned_df["monthly_charges"].mean()), 2),
            },
            "total_charges": {
                "min": round(float(cleaned_df["total_charges"].min()), 2),
                "max": round(float(cleaned_df["total_charges"].max()), 2),
                "mean": round(float(cleaned_df["total_charges"].mean()), 2),
            },
        },
        "target_distribution": {
            "total_customers": total_customers,
            "retained_customers": total_customers - churned_count,
            "churned_customers": churned_count,
            "churn_rate_pct": round((churned_count / total_customers) * 100, 2),
            "labels": {str(k): int(v) for k, v in churn_counts.items()},
        },
        "data_limitations": [
            "Retrospective cross-sectional snapshot; not a prospective forecasting dataset.",
            (
                "Historical monthly charges reflect snapshot billing, "
                "not validated future revenue loss."
            ),
            "No temporal observation dates or retention intervention history are present.",
        ],
    }

    return cleaned_df, report


def run_pipeline(
    raw_path: Path | None = None,
    output_path: Path = DEFAULT_CLEANED_DATA_PATH,
    report_path: Path = DEFAULT_QUALITY_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run end-to-end load, validate, clean, save CSV, and write quality report."""
    source_path = Path(raw_path) if raw_path is not None else get_raw_data_path()
    raw_sha256_before = compute_sha256(source_path)

    raw_df = load_raw_data(source_path)
    cleaned_df, report = clean_telco_data(raw_df)

    report["source_file"] = {
        "name": source_path.name,
        "sha256": raw_sha256_before,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Confirm raw file was not altered
    if compute_sha256(source_path) != raw_sha256_before:
        raise RuntimeError("Raw dataset checksum changed unexpectedly during pipeline execution.")

    LOGGER.info(
        "Cleaned dataset saved to %s (%d rows x %d columns).",
        output_path,
        cleaned_df.shape[0],
        cleaned_df.shape[1],
    )
    LOGGER.info("Quality report saved to %s.", report_path)
    return cleaned_df, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and validate the Telco Churn dataset.")
    parser.add_argument("--input", type=Path, default=None, help="Raw CSV path override.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLEANED_DATA_PATH,
        help="Destination path for cleaned CSV.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_QUALITY_REPORT_PATH,
        help="Destination path for JSON data quality report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        run_pipeline(raw_path=args.input, output_path=args.output, report_path=args.report)
    except Exception as exc:
        LOGGER.error("Data pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
