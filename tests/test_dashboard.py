"""Automated tests for Phase 6 RetentionIQ Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data_access import (  # noqa: E402
    compute_executive_kpis,
    load_dashboard_data,
    load_model_metadata,
    load_shap_global_importance,
    validate_new_customer_inputs,
)

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def test_offline_demo_data_loading_and_kpis() -> None:
    customers_df, intel_df, status = load_dashboard_data(prefer_db=False)
    assert status.mode == "Offline Demo"
    assert status.is_live_db is False
    assert len(customers_df) == 7043
    assert len(intel_df) == 7043

    kpis = compute_executive_kpis(customers_df, intel_df)
    assert kpis["total_customers"] == 7043
    assert kpis["churned_customers"] + kpis["retained_customers"] == 7043
    assert 26.0 < float(kpis["observed_churn_rate_pct"]) < 27.0
    assert float(kpis["total_monthly_billing"]) > float(kpis["churned_monthly_billing"]) > 0

    shap_df = load_shap_global_importance(prefer_db=False)
    assert len(shap_df) == 122

    meta = load_model_metadata()
    assert meta["selected_threshold"] == 0.34


def test_new_customer_form_validation_rules() -> None:
    valid_payload = {
        "tenure_months": 12,
        "monthly_charges": 75.0,
        "total_charges": 900.0,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "Yes",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "No",
    }
    assert validate_new_customer_inputs(valid_payload) == []

    bad_phone = {**valid_payload, "phone_service": "No", "multiple_lines": "Yes"}
    assert any("Multiple lines" in err for err in validate_new_customer_inputs(bad_phone))

    bad_internet = {**valid_payload, "internet_service": "No", "online_security": "Yes"}
    assert any("online_security" in err for err in validate_new_customer_inputs(bad_internet))


@pytest.mark.parametrize(
    "page_rel_path",
    [
        "main.py",
        "pages/1_executive_overview.py",
        "pages/2_customer_analytics.py",
        "pages/3_churn_intelligence.py",
        "pages/4_ai_explainability.py",
        "pages/5_customer_explorer.py",
        "pages/6_campaign_simulator.py",
        "pages/7_model_performance.py",
    ],
)
def test_streamlit_pages_render_without_exception(page_rel_path: str) -> None:
    at = AppTest.from_file(str(APP_DIR / page_rel_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{page_rel_path} raised exception: {at.exception}"
