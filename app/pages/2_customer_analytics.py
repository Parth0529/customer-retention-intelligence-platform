"""Page 2 — Customer Analytics."""

from __future__ import annotations

import streamlit as st
from app.charts import (
    chart_churn_by_category,
    chart_churn_heatmap,
    chart_distribution_by_churn,
)
from app.data_access import load_dashboard_data
from app.ui import (
    format_currency,
    format_pct,
    render_download_csv,
    render_page_header,
)

customers_df, _intel_df, status = load_dashboard_data()
render_page_header(
    "Customer Analytics",
    "Descriptive cohort segmentation across contracts, payments, tenure, "
    "and services (retrospective snapshot).",
    status,
)

with st.expander("Cohort Filters", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    contracts = sorted(customers_df["contract_type"].unique().tolist())
    payments = sorted(customers_df["payment_method"].unique().tolist())
    internets = sorted(customers_df["internet_service"].unique().tolist())
    tenure_order = ["0-12 months", "13-24 months", "25-48 months", "49-60 months", "61-72 months"]

    sel_contracts = c1.multiselect("Contract Type", contracts, default=contracts)
    sel_payments = c2.multiselect("Payment Method", payments, default=payments)
    sel_internets = c3.multiselect("Internet Service", internets, default=internets)
    sel_tenures = c4.multiselect("Tenure Segment", tenure_order, default=tenure_order)

    min_mc = float(customers_df["monthly_charges"].min())
    max_mc = float(customers_df["monthly_charges"].max())
    mc_range = st.slider(
        "Monthly Charges Range ($)",
        min_value=min_mc,
        max_value=max_mc,
        value=(min_mc, max_mc),
    )

filtered = customers_df[
    customers_df["contract_type"].isin(sel_contracts)
    & customers_df["payment_method"].isin(sel_payments)
    & customers_df["internet_service"].isin(sel_internets)
    & customers_df["tenure_segment"].isin(sel_tenures)
    & customers_df["monthly_charges"].between(mc_range[0], mc_range[1])
].copy()

if filtered.empty:
    st.warning("No records match the selected cohort filters.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cohort Customers", f"{len(filtered):,}")
k2.metric("Observed Churn Rate", format_pct(float(filtered["churn_flag"].mean()) * 100.0))
k3.metric("Avg Monthly Charges", format_currency(float(filtered["monthly_charges"].mean())))
k4.metric("Avg Tenure (Months)", f"{float(filtered['tenure_months'].mean()):.1f}")

r1c1, r1c2 = st.columns(2)
with r1c1:
    st.plotly_chart(
        chart_distribution_by_churn(
            filtered,
            "tenure_months",
            "Tenure Distribution (Retained vs Churned)",
            "Tenure (Months)",
        ),
        use_container_width=True,
    )
with r1c2:
    st.plotly_chart(
        chart_distribution_by_churn(
            filtered,
            "monthly_charges",
            "Monthly Charges Distribution (Retained vs Churned)",
            "Monthly Charges ($)",
        ),
        use_container_width=True,
    )

r2c1, r2c2 = st.columns(2)
with r2c1:
    st.plotly_chart(
        chart_churn_by_category(
            filtered,
            "payment_method",
            "Observed Churn Rate by Payment Method",
            "Payment Method",
        ),
        use_container_width=True,
    )
with r2c2:
    st.plotly_chart(
        chart_churn_by_category(
            filtered,
            "internet_service",
            "Observed Churn Rate by Internet Service",
            "Internet Service",
        ),
        use_container_width=True,
    )

r3c1, r3c2 = st.columns(2)
with r3c1:
    st.plotly_chart(
        chart_churn_heatmap(
            filtered,
            "contract_type",
            "internet_service",
            "Observed Churn Rate (%) — Contract × Internet",
        ),
        use_container_width=True,
    )
with r3c2:
    st.plotly_chart(
        chart_churn_heatmap(
            filtered,
            "contract_type",
            "payment_method",
            "Observed Churn Rate (%) — Contract × Payment",
        ),
        use_container_width=True,
    )

st.subheader("Service-Level Segment Breakdown")
service_dim = st.selectbox(
    "Service Dimension",
    [
        "online_security",
        "tech_support",
        "online_backup",
        "device_protection",
        "streaming_tv",
        "streaming_movies",
    ],
)
seg_table = filtered.groupby(service_dim, as_index=False).agg(
    customers=("customer_id", "count"),
    churned=("churn_flag", "sum"),
    avg_monthly_charges=("monthly_charges", "mean"),
    total_monthly_billing=("monthly_charges", "sum"),
)
seg_table["churn_rate_pct"] = (seg_table["churned"] / seg_table["customers"] * 100.0).round(2)
seg_table["avg_monthly_charges"] = seg_table["avg_monthly_charges"].round(2)
seg_table["total_monthly_billing"] = seg_table["total_monthly_billing"].round(2)
st.dataframe(
    seg_table.sort_values("churn_rate_pct", ascending=False),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Note: All figures on this page describe retrospective cross-sectional associations "
    "in the IBM Telco snapshot; no causal effects or temporal trends are implied."
)
render_download_csv(
    filtered, "retentioniq_filtered_customer_analytics.csv", "Download Filtered Cohort CSV"
)
