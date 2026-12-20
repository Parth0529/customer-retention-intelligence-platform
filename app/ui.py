"""Shared UI styling, formatting, and layout components for RetentionIQ."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_access import DataSourceStatus

RISK_COLORS: dict[str, str] = {
    "Low": "#10B981",
    "Medium": "#F59E0B",
    "High": "#F97316",
    "Critical": "#EF4444",
}

ACCENT_CYAN = "#0EA5E9"
ACCENT_BLUE = "#3B82F6"
SLATE_MUTED = "#94A3B8"
TEXT_PRIMARY = "#E2E8F0"
CARD_BG = "#111A2E"
NAVY_BG = "#0B1120"


def apply_page_style() -> None:
    """Apply clean, restrained enterprise SaaS typography and card polish."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background-color: #111A2E;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.84rem;
        }
        [data-testid="stMetricValue"] {
            color: #F8FAFC;
            font-size: 1.55rem;
            font-weight: 650;
        }
        .rq-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid #1E293B;
            background-color: #111A2E;
            color: #38BDF8;
        }
        .rq-section-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #38BDF8;
            font-weight: 650;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, status: DataSourceStatus | None = None) -> None:
    """Render a consistent page header with active data-source badge."""
    col_title, col_badge = st.columns([4, 1.4], vertical_alignment="center")
    with col_title:
        st.title(title)
        st.caption(subtitle)
    with col_badge:
        if status is not None:
            label = "Live PostgreSQL" if status.is_live_db else "Offline Demo Mode"
            color = "#10B981" if status.is_live_db else "#F59E0B"
            st.markdown(
                f'<div style="text-align:right;"><span class="rq-badge" style="color:{color};">'
                f"{label}</span></div>",
                unsafe_allow_html=True,
            )


def render_sidebar_brand(status: DataSourceStatus) -> None:
    """Render sidebar brand block and connection status."""
    st.sidebar.markdown("### RetentionIQ")
    st.sidebar.caption("Customer Retention Intelligence Platform")
    if status.is_live_db:
        st.sidebar.success("Source: PostgreSQL (Live)", icon=":material/database:")
    else:
        st.sidebar.warning("Source: Offline Demo Mode", icon=":material/cloud_off:")
    st.sidebar.caption(status.detail)
    st.sidebar.divider()


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def format_pct(value: float) -> str:
    return f"{value:.2f}%"


def render_download_csv(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    """Render a standardized UTF-8 CSV download button."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )
