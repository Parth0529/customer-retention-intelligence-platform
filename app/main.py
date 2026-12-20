"""RetentionIQ — Customer Retention Intelligence Platform entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.data_access import load_dashboard_data  # noqa: E402
from app.ui import apply_page_style, render_sidebar_brand  # noqa: E402

st.set_page_config(
    page_title="RetentionIQ — Customer Retention Intelligence Platform",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_page_style()

try:
    _cust_df, _intel_df, status = load_dashboard_data()
except FileNotFoundError as exc:
    st.error(f"Required dashboard artifacts or database could not be loaded: {exc}")
    st.stop()

render_sidebar_brand(status)

pages = [
    st.Page(
        "pages/1_executive_overview.py", title="Executive Overview", icon=":material/dashboard:"
    ),
    st.Page(
        "pages/2_customer_analytics.py", title="Customer Analytics", icon=":material/insights:"
    ),
    st.Page("pages/3_churn_intelligence.py", title="Churn Intelligence", icon=":material/warning:"),
    st.Page(
        "pages/4_ai_explainability.py", title="AI Explainability", icon=":material/psychology:"
    ),
    st.Page(
        "pages/5_customer_explorer.py", title="Customer Explorer", icon=":material/person_search:"
    ),
    st.Page(
        "pages/6_campaign_simulator.py", title="Campaign Simulator", icon=":material/calculate:"
    ),
    st.Page(
        "pages/7_model_performance.py", title="Model Performance", icon=":material/model_training:"
    ),
]

navigation = st.navigation(pages, position="sidebar")
navigation.run()
