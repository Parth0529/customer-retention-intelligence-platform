"""PostgreSQL integration layer using SQLAlchemy 2.x and Psycopg 3.

Never prints, logs, or exposes database credentials. Uses transactional,
idempotent upserts and never drops existing databases, schemas, or tables.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import Engine, text

from retention.config import (
    ANALYTICS_VIEWS_SQL_PATH,
    DEFAULT_CLEANED_DATA_PATH,
    SCHEMA_SQL_PATH,
    SQL_DIR,
    get_database_url,
)

PREDICTIONS_SCHEMA_SQL_PATH = SQL_DIR / "predictions_schema.sql"
INTELLIGENCE_SCHEMA_SQL_PATH = SQL_DIR / "intelligence_schema.sql"

LOGGER = logging.getLogger(__name__)


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine backed by Psycopg 3."""
    url = database_url if database_url is not None else get_database_url()
    return sa.create_engine(url, pool_pre_ping=True, future=True)


def execute_sql_file(engine: Engine, sql_path: Path) -> None:
    """Execute a SQL script file inside a single database transaction."""
    sql_path = Path(sql_path)
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")

    script = sql_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        raw_conn = conn.connection.driver_connection
        with raw_conn.cursor() as cur:
            # Passing no parameters skips Psycopg placeholder parsing for literal '%'.
            cur.execute(script)
    LOGGER.info("Executed SQL script successfully: %s", sql_path.name)


def initialize_schema_and_views(engine: Engine) -> None:
    """Apply idempotent schema DDL and analytical views without dropping objects."""
    execute_sql_file(engine, SCHEMA_SQL_PATH)
    execute_sql_file(engine, ANALYTICS_VIEWS_SQL_PATH)


def initialize_predictions_schema(engine: Engine) -> None:
    """Apply idempotent churn_predictions table DDL without touching existing objects."""
    execute_sql_file(engine, PREDICTIONS_SCHEMA_SQL_PATH)


def initialize_intelligence_schema(engine: Engine) -> None:
    """Apply idempotent Phase 5 retention intelligence DDL without modifying existing tables."""
    execute_sql_file(engine, INTELLIGENCE_SCHEMA_SQL_PATH)


def load_customer_intelligence(engine: Engine, intelligence_df: pd.DataFrame) -> dict[str, int]:
    """Transactionally and idempotently upsert customer retention intelligence rows."""
    required_cols = [
        "customer_id",
        "model_version",
        "evaluation_split",
        "intelligence_version",
        "predicted_probability",
        "threshold_used",
        "predicted_churn",
        "risk_tier",
        "monthly_revenue_at_risk",
        "illustrative_revenue_exposure",
        "exposure_horizon_months",
        "priority_score",
        "priority_rank",
        "action_code",
        "recommended_action",
        "recommendation_rationale",
        "recommendation_priority",
        "estimated_intervention_cost_usd",
        "action_driver",
        "raw_margin_logit",
        "raw_uncalibrated_probability",
        "top_risk_drivers",
        "top_protective_drivers",
    ]
    missing = [col for col in required_cols if col not in intelligence_df.columns]
    if missing:
        raise ValueError(f"Missing required intelligence columns: {missing}")

    upsert_sql = text(
        """
        INSERT INTO customer_retention_intelligence (
            customer_id, model_version, evaluation_split, intelligence_version,
            predicted_probability, threshold_used, predicted_churn, risk_tier,
            monthly_revenue_at_risk, illustrative_revenue_exposure, exposure_horizon_months,
            priority_score, priority_rank, action_code, recommended_action,
            recommendation_rationale, recommendation_priority, estimated_intervention_cost_usd,
            action_driver, raw_margin_logit, raw_uncalibrated_probability,
            top_risk_drivers, top_protective_drivers
        )
        VALUES (
            :customer_id, :model_version, :evaluation_split, :intelligence_version,
            :predicted_probability, :threshold_used, :predicted_churn, :risk_tier,
            :monthly_revenue_at_risk, :illustrative_revenue_exposure, :exposure_horizon_months,
            :priority_score, :priority_rank, :action_code, :recommended_action,
            :recommendation_rationale, :recommendation_priority, :estimated_intervention_cost_usd,
            :action_driver, :raw_margin_logit, :raw_uncalibrated_probability,
            CAST(:top_risk_drivers AS JSONB), CAST(:top_protective_drivers AS JSONB)
        )
        ON CONFLICT (customer_id, model_version, evaluation_split, intelligence_version)
        DO UPDATE SET
            predicted_probability = EXCLUDED.predicted_probability,
            threshold_used = EXCLUDED.threshold_used,
            predicted_churn = EXCLUDED.predicted_churn,
            risk_tier = EXCLUDED.risk_tier,
            monthly_revenue_at_risk = EXCLUDED.monthly_revenue_at_risk,
            illustrative_revenue_exposure = EXCLUDED.illustrative_revenue_exposure,
            exposure_horizon_months = EXCLUDED.exposure_horizon_months,
            priority_score = EXCLUDED.priority_score,
            priority_rank = EXCLUDED.priority_rank,
            action_code = EXCLUDED.action_code,
            recommended_action = EXCLUDED.recommended_action,
            recommendation_rationale = EXCLUDED.recommendation_rationale,
            recommendation_priority = EXCLUDED.recommendation_priority,
            estimated_intervention_cost_usd = EXCLUDED.estimated_intervention_cost_usd,
            action_driver = EXCLUDED.action_driver,
            raw_margin_logit = EXCLUDED.raw_margin_logit,
            raw_uncalibrated_probability = EXCLUDED.raw_uncalibrated_probability,
            top_risk_drivers = EXCLUDED.top_risk_drivers,
            top_protective_drivers = EXCLUDED.top_protective_drivers,
            generated_at = NOW();
        """
    )

    df_copy = intelligence_df[required_cols].copy()
    for json_col in ("top_risk_drivers", "top_protective_drivers"):
        df_copy[json_col] = df_copy[json_col].apply(
            lambda v: v if isinstance(v, str) else json.dumps(v if isinstance(v, list) else [])
        )

    records = _to_python_records(df_copy)
    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
        total = int(
            conn.execute(text("SELECT COUNT(*) FROM customer_retention_intelligence")).scalar_one()
        )
        split_rows = conn.execute(
            text(
                """
                SELECT evaluation_split, COUNT(*)::INTEGER
                FROM customer_retention_intelligence
                GROUP BY evaluation_split
                ORDER BY evaluation_split
                """
            )
        ).all()

    counts = {"total": total}
    for split_name, cnt in split_rows:
        counts[str(split_name)] = int(cnt)
    LOGGER.info("Upserted customer retention intelligence into PostgreSQL: %s", counts)
    return counts


def load_shap_global_importance(engine: Engine, importance_df: pd.DataFrame) -> int:
    """Transactionally and idempotently upsert global SHAP feature importance rows."""
    required_cols = [
        "model_version",
        "evaluation_split",
        "feature_level",
        "feature_name",
        "original_feature",
        "display_name",
        "importance_rank",
        "mean_abs_shap",
        "mean_shap",
        "pct_of_total_abs_shap",
        "explanation_space",
    ]
    missing = [col for col in required_cols if col not in importance_df.columns]
    if missing:
        raise ValueError(f"Missing required SHAP importance columns: {missing}")

    upsert_sql = text(
        """
        INSERT INTO shap_global_importance (
            model_version, evaluation_split, feature_level, feature_name,
            original_feature, display_name, importance_rank,
            mean_abs_shap, mean_shap, pct_of_total_abs_shap, explanation_space
        )
        VALUES (
            :model_version, :evaluation_split, :feature_level, :feature_name,
            :original_feature, :display_name, :importance_rank,
            :mean_abs_shap, :mean_shap, :pct_of_total_abs_shap, :explanation_space
        )
        ON CONFLICT (model_version, evaluation_split, feature_level, feature_name)
        DO UPDATE SET
            original_feature = EXCLUDED.original_feature,
            display_name = EXCLUDED.display_name,
            importance_rank = EXCLUDED.importance_rank,
            mean_abs_shap = EXCLUDED.mean_abs_shap,
            mean_shap = EXCLUDED.mean_shap,
            pct_of_total_abs_shap = EXCLUDED.pct_of_total_abs_shap,
            explanation_space = EXCLUDED.explanation_space,
            generated_at = NOW();
        """
    )
    records = _to_python_records(importance_df[required_cols])
    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
        total = int(conn.execute(text("SELECT COUNT(*) FROM shap_global_importance")).scalar_one())
    LOGGER.info("Upserted global SHAP importance rows into PostgreSQL: total=%d", total)
    return total


def load_predictions(engine: Engine, predictions_df: pd.DataFrame) -> dict[str, int]:
    """Transactionally and idempotently upsert model predictions into PostgreSQL."""
    required_cols = [
        "customer_id",
        "model_version",
        "model_name",
        "evaluation_split",
        "predicted_probability",
        "threshold_used",
        "predicted_churn",
    ]
    missing = [col for col in required_cols if col not in predictions_df.columns]
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")

    upsert_sql = text(
        """
        INSERT INTO churn_predictions (
            customer_id, model_version, model_name, evaluation_split,
            predicted_probability, threshold_used, predicted_churn
        )
        VALUES (
            :customer_id, :model_version, :model_name, :evaluation_split,
            :predicted_probability, :threshold_used, :predicted_churn
        )
        ON CONFLICT (customer_id, model_version, evaluation_split) DO UPDATE SET
            model_name = EXCLUDED.model_name,
            predicted_probability = EXCLUDED.predicted_probability,
            threshold_used = EXCLUDED.threshold_used,
            predicted_churn = EXCLUDED.predicted_churn,
            scored_at = NOW();
        """
    )

    records = _to_python_records(predictions_df[required_cols])
    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
        total = int(conn.execute(text("SELECT COUNT(*) FROM churn_predictions")).scalar_one())
        split_rows = conn.execute(
            text(
                """
                SELECT evaluation_split, COUNT(*)::INTEGER
                FROM churn_predictions
                GROUP BY evaluation_split
                ORDER BY evaluation_split
                """
            )
        ).all()

    counts = {"total": total}
    for split_name, cnt in split_rows:
        counts[str(split_name)] = int(cnt)
    LOGGER.info("Upserted churn predictions into PostgreSQL: %s", counts)
    return counts


def _to_python_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame slice into native Python dicts safe for Psycopg binds."""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                clean_row[key] = value.item()
            else:
                clean_row[key] = value
        records.append(clean_row)
    return records


def load_cleaned_data(engine: Engine, cleaned_df: pd.DataFrame) -> dict[str, int]:
    """Transactionally and idempotently upsert cleaned records into PostgreSQL."""
    customers_cols = [
        "customer_id",
        "gender",
        "is_senior_citizen",
        "has_partner",
        "has_dependents",
        "tenure_months",
    ]
    services_cols = [
        "customer_id",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
    ]
    billing_cols = [
        "customer_id",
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

    upsert_customers = text(
        """
        INSERT INTO customers (
            customer_id, gender, is_senior_citizen, has_partner, has_dependents, tenure_months
        )
        VALUES (
            :customer_id, :gender, :is_senior_citizen, :has_partner, :has_dependents, :tenure_months
        )
        ON CONFLICT (customer_id) DO UPDATE SET
            gender = EXCLUDED.gender,
            is_senior_citizen = EXCLUDED.is_senior_citizen,
            has_partner = EXCLUDED.has_partner,
            has_dependents = EXCLUDED.has_dependents,
            tenure_months = EXCLUDED.tenure_months,
            loaded_at = NOW();
        """
    )

    upsert_services = text(
        """
        INSERT INTO customer_services (
            customer_id, phone_service, multiple_lines, internet_service,
            online_security, online_backup, device_protection, tech_support,
            streaming_tv, streaming_movies
        )
        VALUES (
            :customer_id, :phone_service, :multiple_lines, :internet_service,
            :online_security, :online_backup, :device_protection, :tech_support,
            :streaming_tv, :streaming_movies
        )
        ON CONFLICT (customer_id) DO UPDATE SET
            phone_service = EXCLUDED.phone_service,
            multiple_lines = EXCLUDED.multiple_lines,
            internet_service = EXCLUDED.internet_service,
            online_security = EXCLUDED.online_security,
            online_backup = EXCLUDED.online_backup,
            device_protection = EXCLUDED.device_protection,
            tech_support = EXCLUDED.tech_support,
            streaming_tv = EXCLUDED.streaming_tv,
            streaming_movies = EXCLUDED.streaming_movies,
            updated_at = NOW();
        """
    )

    upsert_billing = text(
        """
        INSERT INTO customer_billing (
            customer_id, contract_type, paperless_billing, payment_method,
            monthly_charges, total_charges, total_charges_was_blank,
            churn_label, churned, churn_flag
        )
        VALUES (
            :customer_id, :contract_type, :paperless_billing, :payment_method,
            :monthly_charges, :total_charges, :total_charges_was_blank,
            :churn_label, :churned, :churn_flag
        )
        ON CONFLICT (customer_id) DO UPDATE SET
            contract_type = EXCLUDED.contract_type,
            paperless_billing = EXCLUDED.paperless_billing,
            payment_method = EXCLUDED.payment_method,
            monthly_charges = EXCLUDED.monthly_charges,
            total_charges = EXCLUDED.total_charges,
            total_charges_was_blank = EXCLUDED.total_charges_was_blank,
            churn_label = EXCLUDED.churn_label,
            churned = EXCLUDED.churned,
            churn_flag = EXCLUDED.churn_flag,
            updated_at = NOW();
        """
    )

    cust_rows = _to_python_records(cleaned_df[customers_cols])
    svc_rows = _to_python_records(cleaned_df[services_cols])
    bill_rows = _to_python_records(cleaned_df[billing_cols])

    with engine.begin() as conn:
        conn.execute(upsert_customers, cust_rows)
        conn.execute(upsert_services, svc_rows)
        conn.execute(upsert_billing, bill_rows)

        counts = {
            "customers": int(conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one()),
            "customer_services": int(
                conn.execute(text("SELECT COUNT(*) FROM customer_services")).scalar_one()
            ),
            "customer_billing": int(
                conn.execute(text("SELECT COUNT(*) FROM customer_billing")).scalar_one()
            ),
        }

    LOGGER.info("Upserted cleaned dataset into PostgreSQL. Table row counts: %s", counts)
    return counts


def query_dataframe(engine: Engine, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Execute a parameterized read query and return results as a DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn, params=params)


def fetch_table_counts(engine: Engine) -> dict[str, int]:
    """Return exact row counts for core tables and analytical base view."""
    objects = (
        "customers",
        "customer_services",
        "customer_billing",
        "vw_customer_analytics_base",
    )
    counts: dict[str, int] = {}
    with engine.connect() as conn:
        for name in objects:
            counts[name] = int(conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar_one())
    return counts


def main() -> int:
    """Apply schema/views and load cleaned CSV into PostgreSQL idempotently."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not DEFAULT_CLEANED_DATA_PATH.exists():
        LOGGER.error(
            "Cleaned dataset not found at %s. Run data_pipeline.py first.",
            DEFAULT_CLEANED_DATA_PATH,
        )
        return 1

    cleaned_df = pd.read_csv(DEFAULT_CLEANED_DATA_PATH)
    engine = get_engine()
    try:
        initialize_schema_and_views(engine)
        counts = load_cleaned_data(engine, cleaned_df)
        LOGGER.info("PostgreSQL load completed cleanly: %s", counts)
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
