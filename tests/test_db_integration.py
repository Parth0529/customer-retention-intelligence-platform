"""PostgreSQL integration tests verifying idempotency, quality, and SQL vs Pandas parity."""

from __future__ import annotations

import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy import Engine, text

from retention.config import DEFAULT_CLEANED_DATA_PATH, get_database_url
from retention.db import (
    fetch_table_counts,
    get_engine,
    initialize_schema_and_views,
    load_cleaned_data,
    query_dataframe,
)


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


@pytest.fixture(scope="module")
def cleaned_df() -> pd.DataFrame:
    if not DEFAULT_CLEANED_DATA_PATH.exists():
        pytest.skip(f"Cleaned dataset not present at {DEFAULT_CLEANED_DATA_PATH}")
    return pd.read_csv(DEFAULT_CLEANED_DATA_PATH)


@pytest.mark.integration
def test_idempotent_double_load_no_duplicates(db_engine: Engine, cleaned_df: pd.DataFrame) -> None:
    initialize_schema_and_views(db_engine)
    first_counts = load_cleaned_data(db_engine, cleaned_df)
    second_counts = load_cleaned_data(db_engine, cleaned_df)

    expected = len(cleaned_df)
    assert first_counts == {
        "customers": expected,
        "customer_services": expected,
        "customer_billing": expected,
    }
    assert second_counts == first_counts

    all_counts = fetch_table_counts(db_engine)
    assert all_counts["vw_customer_analytics_base"] == expected


@pytest.mark.integration
def test_database_referential_and_quality_checks(db_engine: Engine) -> None:
    with db_engine.connect() as conn:
        orphans = conn.execute(
            text(
                """
                SELECT
                    (
                        SELECT COUNT(*) FROM customer_services s
                        WHERE NOT EXISTS (
                            SELECT 1 FROM customers c WHERE c.customer_id = s.customer_id
                        )
                    )
                    + (
                        SELECT COUNT(*) FROM customer_billing b
                        WHERE NOT EXISTS (
                            SELECT 1 FROM customers c WHERE c.customer_id = b.customer_id
                        )
                    )
                    + (
                        SELECT COUNT(*) FROM customers c
                        WHERE NOT EXISTS (
                            SELECT 1 FROM customer_services s WHERE s.customer_id = c.customer_id
                        )
                    )
                    + (
                        SELECT COUNT(*) FROM customers c
                        WHERE NOT EXISTS (
                            SELECT 1 FROM customer_billing b WHERE b.customer_id = c.customer_id
                        )
                    )
                """
            )
        ).scalar_one()
        assert int(orphans) == 0

        dup_ids = conn.execute(
            text(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT customer_id FROM customers
                    GROUP BY customer_id
                    HAVING COUNT(*) > 1
                ) t
                """
            )
        ).scalar_one()
        assert int(dup_ids) == 0

        blank_audit = conn.execute(
            text(
                """
                SELECT COUNT(*), MIN(c.tenure_months), MAX(c.tenure_months),
                       COUNT(*) FILTER (WHERE b.total_charges <> 0.00),
                       COUNT(*) FILTER (WHERE b.churned)
                FROM customers c
                INNER JOIN customer_billing b ON b.customer_id = c.customer_id
                WHERE b.total_charges_was_blank = TRUE
                """
            )
        ).one()
        assert tuple(int(v) for v in blank_audit) == (11, 0, 0, 0, 0)


@pytest.mark.integration
def test_sql_kpis_match_pandas(db_engine: Engine, cleaned_df: pd.DataFrame) -> None:
    kpi = query_dataframe(db_engine, "SELECT * FROM vw_kpi_summary").iloc[0]

    assert int(kpi["total_customers"]) == len(cleaned_df)
    assert int(kpi["retained_customers"]) == int((cleaned_df["churn_flag"] == 0).sum())
    assert int(kpi["churned_customers"]) == int((cleaned_df["churn_flag"] == 1).sum())
    assert float(kpi["churn_rate_pct"]) == round(float(cleaned_df["churn_flag"].mean() * 100), 2)
    assert float(kpi["avg_monthly_charges"]) == round(
        float(cleaned_df["monthly_charges"].mean()), 2
    )
    assert float(kpi["total_monthly_charges_snapshot"]) == round(
        float(cleaned_df["monthly_charges"].sum()), 2
    )
    assert float(kpi["churned_monthly_charges_snapshot"]) == round(
        float(cleaned_df.loc[cleaned_df["churn_flag"] == 1, "monthly_charges"].sum()), 2
    )

    # Contract-level parity
    sql_contract = query_dataframe(
        db_engine,
        """
        SELECT contract_type, total_customers, churned_customers, churn_rate_pct
        FROM vw_churn_by_contract
        """,
    ).set_index("contract_type")
    pd_contract = cleaned_df.groupby("contract_type").agg(
        total_customers=("customer_id", "count"),
        churned_customers=("churn_flag", "sum"),
        churn_rate_pct=("churn_flag", lambda s: round(float(s.mean() * 100), 2)),
    )
    for contract in pd_contract.index:
        assert int(sql_contract.loc[contract, "total_customers"]) == int(
            pd_contract.loc[contract, "total_customers"]
        )
        assert int(sql_contract.loc[contract, "churned_customers"]) == int(
            pd_contract.loc[contract, "churned_customers"]
        )
        assert float(sql_contract.loc[contract, "churn_rate_pct"]) == float(
            pd_contract.loc[contract, "churn_rate_pct"]
        )
