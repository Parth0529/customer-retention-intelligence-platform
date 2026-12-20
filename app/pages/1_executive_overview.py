"""Page 1 — Executive Overview."""

from __future__ import annotations

import streamlit as st
from app.charts import (
    chart_churn_by_category,
    chart_risk_distribution,
)
from app.data_access import compute_executive_kpis, load_dashboard_data
from app.ui import (
    format_currency,
    format_pct,
    render_download_csv,
    render_page_header,
)

customers_df, intel_df, status = load_dashboard_data()
render_page_header(
    "Executive Overview",
    "Retrospective dataset snapshot paired with model-estimated churn risk & exposure.",
    status,
)

# Sidebar / top filters
with st.expander("Filters", expanded=False):
    f_col1, f_col2, f_col3 = st.columns(3)
    contracts = sorted(customers_df["contract_type"].unique().tolist())
    internets = sorted(customers_df["internet_service"].unique().tolist())
    tiers = ["Low", "Medium", "High", "Critical"]
    sel_contracts = f_col1.multiselect("Contract Type", contracts, default=contracts)
    sel_internet = f_col2.multiselect("Internet Service", internets, default=internets)
    sel_tiers = f_col3.multiselect("Model Risk Tier", tiers, default=tiers)

filt_customers = customers_df[
    customers_df["contract_type"].isin(sel_contracts)
    & customers_df["internet_service"].isin(sel_internet)
].copy()
filt_intel = intel_df[
    intel_df["contract_type"].isin(sel_contracts)
    & intel_df["internet_service"].isin(sel_internet)
    & intel_df["risk_tier"].isin(sel_tiers)
].copy()

# Align customers with selected risk tiers when a subset of tiers is chosen
if len(sel_tiers) < 4:
    filt_customers = filt_customers[
        filt_customers["customer_id"].isin(filt_intel["customer_id"])
    ].copy()

if filt_customers.empty:
    st.info("No customers match the selected filters. Adjust filter selections above.")
    st.stop()

kpis = compute_executive_kpis(filt_customers, filt_intel)

st.markdown(
    '<div class="rq-section-label">Observed Historical Snapshot</div>', unsafe_allow_html=True
)
obs1, obs2, obs3, obs4, obs5 = st.columns(5)
obs1.metric("Total Customers", f"{kpis['total_customers']:,}")
obs2.metric("Observed Churn Rate", format_pct(float(kpis["observed_churn_rate_pct"])))
obs3.metric(
    "Retained / Churned",
    f"{kpis['retained_customers']:,} / {kpis['churned_customers']:,}",
)
obs4.metric("Total Monthly Billing", format_currency(float(kpis["total_monthly_billing"])))
obs5.metric("Observed Churned Billing/Mo", format_currency(float(kpis["churned_monthly_billing"])))

st.markdown(
    '<div class="rq-section-label" style="margin-top:0.8rem;">'
    "Model-Estimated Risk & Illustrative Exposure (XGBoost v1.0.0)</div>",
    unsafe_allow_html=True,
)
mod1, mod2, mod3, mod4 = st.columns(4)
mod1.metric("Flagged Churn (p >= 0.34)", f"{kpis['flagged_churn_count']:,}")
mod2.metric("High + Critical Tier", f"{kpis['high_critical_count']:,}")
mod3.metric("Model Monthly Risk", format_currency(float(kpis["model_monthly_risk"])))
mod4.metric(
    "Illustrative 6-Mo Exposure",
    format_currency(float(kpis["model_illustrative_exposure"])),
    help=(
        "Sum of calibrated_probability * monthly_charges * 6 months. "
        "Illustrative only — not actual financial loss."
    ),
)

# Charts row
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(chart_risk_distribution(filt_intel), use_container_width=True)
with c2:
    st.plotly_chart(
        chart_churn_by_category(
            filt_customers,
            "contract_type",
            "Observed Churn Rate by Contract Type",
            "Contract Type",
            sort_order=["Month-to-month", "One year", "Two year"],
        ),
        use_container_width=True,
    )

c3, c4 = st.columns(2)
with c3:
    tenure_order = ["0-12 months", "13-24 months", "25-48 months", "49-60 months", "61-72 months"]
    st.plotly_chart(
        chart_churn_by_category(
            filt_customers,
            "tenure_segment",
            "Observed Churn Rate by Tenure Segment",
            "Tenure Segment",
            sort_order=tenure_order,
        ),
        use_container_width=True,
    )
with c4:
    cohorts = filt_customers.groupby(
        ["contract_type", "internet_service", "payment_method"], as_index=False
    ).agg(
        customers=("customer_id", "count"),
        churned=("churn_flag", "sum"),
        avg_monthly_charges=("monthly_charges", "mean"),
    )
    cohorts = cohorts[cohorts["customers"] >= 30].copy()
    cohorts["churn_rate_pct"] = (cohorts["churned"] / cohorts["customers"] * 100.0).round(2)
    cohorts["avg_monthly_charges"] = cohorts["avg_monthly_charges"].round(2)
    cohorts = cohorts.sort_values("churn_rate_pct", ascending=False).head(8)
    st.subheader("Top High-Risk Historical Cohorts (n >= 30)")
    st.dataframe(cohorts, use_container_width=True, hide_index=True)

# Dynamic executive insights computed from actual filtered data
top_contract = (
    filt_customers.groupby("contract_type")["churn_flag"].mean().sort_values(ascending=False)
)
top_contract_name = str(top_contract.index[0])
top_contract_rate = float(top_contract.iloc[0]) * 100.0

early_tenure = filt_customers[filt_customers["tenure_months"] <= 12]
early_rate = float(early_tenure["churn_flag"].mean()) * 100.0 if len(early_tenure) else 0.0

st.subheader("Executive Snapshot Insights")
ins1, ins2, ins3 = st.columns(3)
ins1.info(
    f"**Highest-Churn Contract:** `{top_contract_name}` shows an observed churn rate of "
    f"**{top_contract_rate:.1f}%** within the current filter."
)
ins2.info(
    f"**Early-Tenure Vulnerability:** Customers in months `0-12` have an observed churn rate of "
    f"**{early_rate:.1f}%** ({len(early_tenure):,} customers)."
)
hc_exposure = float(
    filt_intel[filt_intel["risk_tier"].isin(["High", "Critical"])][
        "illustrative_revenue_exposure"
    ].sum()
)
ins3.info(
    f"**Model Concentration:** `{kpis['high_critical_count']:,}` customers in High/Critical tiers "
    f"represent **{format_currency(hc_exposure)}** in illustrative 6-month exposure."
)

render_download_csv(
    filt_intel[
        [
            "customer_id",
            "evaluation_split",
            "contract_type",
            "internet_service",
            "tenure_months",
            "monthly_charges",
            "churned",
            "predicted_probability",
            "risk_tier",
            "illustrative_revenue_exposure",
            "action_code",
        ]
    ],
    filename="retentioniq_executive_snapshot.csv",
    label="Download Filtered Snapshot CSV",
)
