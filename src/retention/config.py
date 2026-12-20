"""Central configuration, filesystem paths, and environment variable helpers.

Credentials are never logged, printed, or embedded in exception messages.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

DEFAULT_RAW_DATA_PATH = RAW_DATA_DIR / "Telco-Customer-Churn.csv"
DEFAULT_CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
DEFAULT_QUALITY_REPORT_PATH = PROCESSED_DATA_DIR / "data_quality_report.json"

SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"
ANALYTICS_VIEWS_SQL_PATH = SQL_DIR / "analytics_views.sql"
QUALITY_CHECKS_SQL_PATH = SQL_DIR / "quality_checks.sql"

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

INTERNET_ADDON_COLUMNS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

ALLOWED_CATEGORICAL_VALUES: dict[str, frozenset[str | int]] = {
    "gender": frozenset({"Female", "Male"}),
    "SeniorCitizen": frozenset({0, 1}),
    "Partner": frozenset({"Yes", "No"}),
    "Dependents": frozenset({"Yes", "No"}),
    "PhoneService": frozenset({"Yes", "No"}),
    "MultipleLines": frozenset({"Yes", "No", "No phone service"}),
    "InternetService": frozenset({"DSL", "Fiber optic", "No"}),
    "OnlineSecurity": frozenset({"Yes", "No", "No internet service"}),
    "OnlineBackup": frozenset({"Yes", "No", "No internet service"}),
    "DeviceProtection": frozenset({"Yes", "No", "No internet service"}),
    "TechSupport": frozenset({"Yes", "No", "No internet service"}),
    "StreamingTV": frozenset({"Yes", "No", "No internet service"}),
    "StreamingMovies": frozenset({"Yes", "No", "No internet service"}),
    "Contract": frozenset({"Month-to-month", "One year", "Two year"}),
    "PaperlessBilling": frozenset({"Yes", "No"}),
    "PaymentMethod": frozenset(
        {
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        }
    ),
    "Churn": frozenset({"Yes", "No"}),
}

RAW_TO_CLEAN_COLUMN_MAP: dict[str, str] = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "is_senior_citizen",
    "Partner": "has_partner",
    "Dependents": "has_dependents",
    "tenure": "tenure_months",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract_type",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn_label",
}

def load_environment() -> None:
    """Load environment variables from the project root ``.env`` file if present."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


def get_raw_data_path() -> Path:
    """Resolve raw CSV path from ``RAW_DATA_PATH`` env var or default."""
    load_environment()
    raw_override = os.environ.get("RAW_DATA_PATH")
    if raw_override:
        candidate = Path(raw_override)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return DEFAULT_RAW_DATA_PATH


def get_database_url() -> str:
    """Return ``DATABASE_URL`` from environment without revealing its value on error."""
    load_environment()
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Copy .env.example to .env and set DATABASE_URL."
        )
    return url
