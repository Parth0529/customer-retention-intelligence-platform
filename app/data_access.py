"""Data access, caching, KPI computation, and form validation for RetentionIQ.

Primary data source: PostgreSQL (never exposes or logs credentials).
Fallback: Clearly labeled Offline Demo Mode using local cleaned CSV & Phase 5 artifacts.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retention.config import (  # noqa: E402
    DEFAULT_CLEANED_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    MODELS_DIR,
)
from retention.data_pipeline import run_pipeline as run_data_pipeline  # noqa: E402
from retention.db import get_engine, query_dataframe  # noqa: E402
from retention.download_data import download_dataset  # noqa: E402
from retention.explainability import (  # noqa: E402
    CalibratedExplainerBundle,
    build_calibrated_ensemble_explainers,
)
from retention.predict import load_model_artifact, predict_churn  # noqa: E402
from retention.retention_intelligence import (  # noqa: E402
    PrioritizationConfig,
    RiskTierConfig,
    build_customer_intelligence_table,
)

INTELLIGENCE_DIR = MODELS_DIR / "intelligence"
FIGURES_DIR = MODELS_DIR / "figures"

CUSTOMER_INTEL_CSV = INTELLIGENCE_DIR / "customer_retention_intelligence.csv"
SHAP_IMPORTANCE_CSV = INTELLIGENCE_DIR / "shap_global_importance.csv"
INTELLIGENCE_SUMMARY_JSON = INTELLIGENCE_DIR / "retention_intelligence_summary.json"
MODEL_METADATA_JSON = MODELS_DIR / "model_metadata.json"

VALID_PHONE_MULTIPLE_LINES = ("No phone service",)
VALID_NO_INTERNET_ADDON = ("No internet service",)


@dataclass(frozen=True)
class DataSourceStatus:
    """Tracks whether live PostgreSQL or Offline Demo Mode is active."""

    mode: str  # "PostgreSQL" or "Offline Demo"
    detail: str
    is_live_db: bool


def _parse_json_column(series: pd.Series) -> pd.Series:
    def _parse(val: Any) -> list[dict[str, Any]]:
        if isinstance(val, list):
            return val
        if isinstance(val, str) and val.strip():
            try:
                parsed = json.loads(val)
                return parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                return []
        return []

    return series.apply(_parse)


def _normalize_intelligence_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = (
        "predicted_probability",
        "threshold_used",
        "monthly_revenue_at_risk",
        "illustrative_revenue_exposure",
        "exposure_horizon_months",
        "priority_score",
        "estimated_intervention_cost_usd",
        "raw_margin_logit",
        "raw_uncalibrated_probability",
        "monthly_charges",
        "total_charges",
    )
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for int_col in ("predicted_churn", "priority_rank", "tenure_months", "churn_flag"):
        if int_col in out.columns:
            out[int_col] = pd.to_numeric(out[int_col], errors="coerce").fillna(0).astype("int64")
    for json_col in ("top_risk_drivers", "top_protective_drivers"):
        if json_col in out.columns:
            out[json_col] = _parse_json_column(out[json_col])
    return out


def _resolve_database_url() -> str | None:
    """Resolve DATABASE_URL from environment or Streamlit secrets without logging it."""
    import os

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = str(st.secrets.get("DATABASE_URL", "")).strip()
        return secret_url or None
    except Exception:
        return None


def _ensure_offline_demo_artifacts() -> None:
    """Bootstrap cleaned CSV and frozen-model intelligence CSV on a clean checkout."""
    if not DEFAULT_CLEANED_DATA_PATH.exists():
        if not DEFAULT_RAW_DATA_PATH.exists():
            download_dataset(output_path=DEFAULT_RAW_DATA_PATH)
        run_data_pipeline(
            raw_path=DEFAULT_RAW_DATA_PATH,
            cleaned_path=DEFAULT_CLEANED_DATA_PATH,
        )

    if not CUSTOMER_INTEL_CSV.exists():
        split_ids_path = MODELS_DIR / "split_ids.json"
        if not split_ids_path.exists():
            raise FileNotFoundError(f"Required split_ids.json not found: {split_ids_path}")
        split_ids = json.loads(split_ids_path.read_text(encoding="utf-8"))
        train_set = set(split_ids.get("train_customer_ids", []))
        test_set = set(split_ids.get("test_customer_ids", []))

        customers_df = pd.read_csv(DEFAULT_CLEANED_DATA_PATH)
        pipeline, metadata = load_model_artifact()
        thr = float(metadata["selected_threshold"])
        preds = predict_churn(pipeline, customers_df, threshold=thr)
        preds["model_version"] = str(metadata["model_version"])
        preds["model_name"] = str(metadata["selected_model"])
        preds["evaluation_split"] = preds["customer_id"].map(
            lambda cid: (
                "test_holdout"
                if cid in test_set
                else ("train_oof" if cid in train_set else "in_sample")
            )
        )
        intel_df = build_customer_intelligence_table(
            customers_df=customers_df,
            predictions_df=preds,
            risk_config=RiskTierConfig(),
            priority_config=PrioritizationConfig(
                illustrative_horizon_months=float(
                    metadata.get("threshold_cost_assumptions", {}).get(
                        "assumed_retention_months", 6.0
                    )
                )
            ),
        )
        intel_df["intelligence_version"] = "bootstrap-v1.0.0"
        CUSTOMER_INTEL_CSV.parent.mkdir(parents=True, exist_ok=True)
        intel_df.to_csv(CUSTOMER_INTEL_CSV, index=False)


@st.cache_data(ttl=300, show_spinner=False)
def load_dashboard_data(
    prefer_db: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, DataSourceStatus]:
    """Load base customer records and Phase 5 intelligence from PostgreSQL or local artifacts."""
    if prefer_db:
        try:
            db_url = _resolve_database_url()
            engine = get_engine(db_url) if db_url else get_engine()
            try:
                customers_df = query_dataframe(
                    engine,
                    "SELECT * FROM vw_customer_analytics_base ORDER BY customer_id",
                )
                intel_df = query_dataframe(
                    engine,
                    """
                    SELECT
                        cri.customer_id,
                        cri.model_version,
                        cri.evaluation_split,
                        cri.intelligence_version,
                        cri.predicted_probability,
                        cri.threshold_used,
                        cri.predicted_churn,
                        cri.risk_tier,
                        cri.monthly_revenue_at_risk,
                        cri.illustrative_revenue_exposure,
                        cri.exposure_horizon_months,
                        cri.priority_score,
                        cri.priority_rank,
                        cri.action_code,
                        cri.recommended_action,
                        cri.recommendation_rationale,
                        cri.recommendation_priority,
                        cri.estimated_intervention_cost_usd,
                        cri.action_driver,
                        cri.raw_margin_logit,
                        cri.raw_uncalibrated_probability,
                        cri.top_risk_drivers,
                        cri.top_protective_drivers,
                        b.tenure_months,
                        b.tenure_segment,
                        b.contract_type,
                        b.payment_method,
                        b.internet_service,
                        b.online_security,
                        b.tech_support,
                        b.online_backup,
                        b.device_protection,
                        b.streaming_tv,
                        b.streaming_movies,
                        b.monthly_charges,
                        b.total_charges,
                        b.churned,
                        b.churn_flag
                    FROM customer_retention_intelligence cri
                    INNER JOIN vw_customer_analytics_base b
                        ON b.customer_id = cri.customer_id
                    ORDER BY cri.evaluation_split, cri.priority_rank
                    """,
                )
                if not customers_df.empty and not intel_df.empty:
                    return (
                        customers_df,
                        _normalize_intelligence_frame(intel_df),
                        DataSourceStatus(
                            mode="PostgreSQL",
                            detail=(
                                "Connected to live PostgreSQL database "
                                "(vw_customer_analytics_base & Phase 5 tables)."
                            ),
                            is_live_db=True,
                        ),
                    )
            finally:
                engine.dispose()
        except Exception:
            # Never expose DB connection strings or credentials; fall back cleanly.
            pass

    if not DEFAULT_CLEANED_DATA_PATH.exists() or not CUSTOMER_INTEL_CSV.exists():
        _ensure_offline_demo_artifacts()

    customers_df = pd.read_csv(DEFAULT_CLEANED_DATA_PATH)
    if "tenure_segment" not in customers_df.columns:
        customers_df["tenure_segment"] = pd.cut(
            customers_df["tenure_months"],
            bins=[-1, 12, 24, 48, 60, 1000],
            labels=["0-12 months", "13-24 months", "25-48 months", "49-60 months", "61-72 months"],
        ).astype(str)
    intel_df = _normalize_intelligence_frame(pd.read_csv(CUSTOMER_INTEL_CSV))
    return (
        customers_df,
        intel_df,
        DataSourceStatus(
            mode="Offline Demo",
            detail="Using local cleaned CSV and precomputed Phase 5 intelligence artifacts.",
            is_live_db=False,
        ),
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_shap_global_importance(prefer_db: bool = True) -> pd.DataFrame:
    """Load precomputed global SHAP importance from PostgreSQL or local CSV."""
    if prefer_db:
        try:
            engine = get_engine()
            try:
                df = query_dataframe(
                    engine,
                    """
                    SELECT model_version, evaluation_split, feature_level, feature_name,
                           original_feature, display_name, importance_rank,
                           mean_abs_shap, mean_shap, pct_of_total_abs_shap, explanation_space
                    FROM shap_global_importance
                    ORDER BY evaluation_split, feature_level, importance_rank
                    """,
                )
                if not df.empty:
                    return df
            finally:
                engine.dispose()
        except Exception:
            pass

    if not SHAP_IMPORTANCE_CSV.exists():
        raise FileNotFoundError(f"Global SHAP importance artifact missing: {SHAP_IMPORTANCE_CSV}")
    return pd.read_csv(SHAP_IMPORTANCE_CSV)


@st.cache_data(ttl=600, show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    """Load frozen model evaluation metadata JSON."""
    if not MODEL_METADATA_JSON.exists():
        raise FileNotFoundError(f"Model metadata not found: {MODEL_METADATA_JSON}")
    return json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))


@st.cache_data(ttl=600, show_spinner=False)
def load_intelligence_summary() -> dict[str, Any]:
    """Load Phase 5 summary JSON."""
    if not INTELLIGENCE_SUMMARY_JSON.exists():
        raise FileNotFoundError(f"Intelligence summary not found: {INTELLIGENCE_SUMMARY_JSON}")
    return json.loads(INTELLIGENCE_SUMMARY_JSON.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_cached_model_and_explainer() -> tuple[Any, dict[str, Any], CalibratedExplainerBundle]:
    """Load the frozen calibrated XGBoost pipeline and build reusable SHAP explainers once."""
    pipeline, metadata = load_model_artifact()
    bundle = build_calibrated_ensemble_explainers(pipeline)
    return pipeline, metadata, bundle


def compute_executive_kpis(
    customers_df: pd.DataFrame,
    intel_df: pd.DataFrame,
) -> dict[str, float | int]:
    """Compute observed snapshot KPIs separately from model-estimated risk KPIs."""
    total_customers = int(len(customers_df))
    if total_customers == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "retained_customers": 0,
            "observed_churn_rate_pct": 0.0,
            "total_monthly_billing": 0.0,
            "churned_monthly_billing": 0.0,
            "flagged_churn_count": 0,
            "high_critical_count": 0,
            "model_monthly_risk": 0.0,
            "model_illustrative_exposure": 0.0,
        }

    churned_mask = customers_df["churned"].astype(bool)
    churned_customers = int(churned_mask.sum())
    retained_customers = total_customers - churned_customers
    observed_churn_rate_pct = churned_customers / total_customers * 100.0
    total_monthly_billing = float(customers_df["monthly_charges"].sum())
    churned_monthly_billing = float(customers_df.loc[churned_mask, "monthly_charges"].sum())

    if len(intel_df) > 0:
        flagged_churn_count = int((intel_df["predicted_churn"] == 1).sum())
        high_critical_count = int(intel_df["risk_tier"].isin(["High", "Critical"]).sum())
        model_monthly_risk = float(intel_df["monthly_revenue_at_risk"].sum())
        model_illustrative_exposure = float(intel_df["illustrative_revenue_exposure"].sum())
    else:
        flagged_churn_count = 0
        high_critical_count = 0
        model_monthly_risk = 0.0
        model_illustrative_exposure = 0.0

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "observed_churn_rate_pct": round(observed_churn_rate_pct, 2),
        "total_monthly_billing": round(total_monthly_billing, 2),
        "churned_monthly_billing": round(churned_monthly_billing, 2),
        "flagged_churn_count": flagged_churn_count,
        "high_critical_count": high_critical_count,
        "model_monthly_risk": round(model_monthly_risk, 2),
        "model_illustrative_exposure": round(model_illustrative_exposure, 2),
    }


def validate_new_customer_inputs(payload: dict[str, Any]) -> list[str]:
    """Validate Telco business rules for a 19-feature new-customer scoring request."""
    errors: list[str] = []
    tenure = float(payload.get("tenure_months", -1))
    monthly = float(payload.get("monthly_charges", -1))
    total = float(payload.get("total_charges", -1))

    if tenure < 0 or tenure > 120:
        errors.append("Tenure (months) must be between 0 and 120.")
    if monthly <= 0 or monthly > 500:
        errors.append("Monthly charges must be between $0.01 and $500.00.")
    if total < 0:
        errors.append("Total charges cannot be negative.")
    if tenure > 0 and total == 0:
        errors.append("Total charges should be > 0 when tenure is greater than 0 months.")

    if payload.get("phone_service") == "No" and payload.get("multiple_lines") != "No phone service":
        errors.append("Multiple lines must be 'No phone service' when Phone service is 'No'.")
    if (
        payload.get("phone_service") == "Yes"
        and payload.get("multiple_lines") == "No phone service"
    ):
        errors.append("Multiple lines cannot be 'No phone service' when Phone service is 'Yes'.")

    internet = payload.get("internet_service")
    addon_fields = (
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
    )
    if internet == "No":
        for field in addon_fields:
            if payload.get(field) != "No internet service":
                errors.append(
                    f"{field} must be 'No internet service' when Internet service is 'No'."
                )
    else:
        for field in addon_fields:
            if payload.get(field) == "No internet service":
                errors.append(
                    f"{field} cannot be 'No internet service' "
                    f"when Internet service is '{internet}'."
                )

    return errors
