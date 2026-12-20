"""Page 3 — Churn Intelligence."""

from __future__ import annotations

import streamlit as st
from app.charts import chart_risk_distribution
from app.data_access import load_dashboard_data, load_intelligence_summary
from app.ui import (
    format_currency,
    render_download_csv,
    render_page_header,
)

_customers_df, intel_df, status = load_dashboard_data()
summary = load_intelligence_summary()

render_page_header(
    "Churn Intelligence",
    "Calibrated risk tiers, prioritization rankings, and rule-based retention actions (Phase 5).",
    status,
)

splits = sorted(intel_df["evaluation_split"].unique().tolist())
default_split_idx = splits.index("test_holdout") if "test_holdout" in splits else 0

top1, top2 = st.columns([1.4, 2.6], vertical_alignment="center")
with top1:
    selected_split = st.selectbox(
        "Evaluation Split",
        splits,
        index=default_split_idx,
        help=(
            "Defaults to held-out test_holdout (n=1,409). "
            "train_oof contains 5-fold out-of-fold scores."
        ),
    )
with top2:
    if selected_split == "test_holdout":
        st.success(
            "Viewing **test_holdout** (1,409 unseen evaluation customers). "
            "Frozen classification threshold: `0.34`."
        )
    else:
        st.warning(
            f"Viewing **{selected_split}** out-of-fold training scores. "
            "Switch to `test_holdout` for unbiased evaluation."
        )

split_df = intel_df[intel_df["evaluation_split"] == selected_split].copy()

with st.expander("Filters", expanded=True):
    f1, f2, f3, f4 = st.columns(4)
    tiers = ["Low", "Medium", "High", "Critical"]
    sel_tiers = f1.multiselect("Risk Tier", tiers, default=["High", "Critical", "Medium"])
    contracts = sorted(split_df["contract_type"].unique().tolist())
    sel_contracts = f2.multiselect("Contract Type", contracts, default=contracts)
    actions = sorted(split_df["action_code"].unique().tolist())
    sel_actions = f3.multiselect("Recommended Action", actions, default=actions)
    prob_range = f4.slider("Calibrated Score Range", 0.0, 1.0, (0.0, 1.0), step=0.02)

filtered = split_df[
    split_df["risk_tier"].isin(sel_tiers)
    & split_df["contract_type"].isin(sel_contracts)
    & split_df["action_code"].isin(sel_actions)
    & split_df["predicted_probability"].between(prob_range[0], prob_range[1])
].sort_values("priority_rank")

if filtered.empty:
    st.info("No customers match the selected filters.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Customers", f"{len(filtered):,}")
m2.metric("Flagged Churn (p >= 0.34)", f"{int((filtered['predicted_churn'] == 1).sum()):,}")
m3.metric(
    "Illustrative 6-Mo Exposure",
    format_currency(float(filtered["illustrative_revenue_exposure"].sum())),
)
m4.metric(
    "Est. Intervention Cost",
    format_currency(float(filtered["estimated_intervention_cost_usd"].sum())),
)

c_left, c_right = st.columns([1.2, 1.3])
with c_left:
    st.plotly_chart(chart_risk_distribution(split_df), use_container_width=True)
with c_right:
    action_summary = (
        filtered.groupby(["action_code", "recommendation_priority"], as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_prob=("predicted_probability", "mean"),
            est_cost_usd=("estimated_intervention_cost_usd", "sum"),
            illustrative_exposure=("illustrative_revenue_exposure", "sum"),
        )
        .sort_values("illustrative_exposure", ascending=False)
    )
    action_summary["avg_prob"] = action_summary["avg_prob"].round(3)
    st.subheader("Action Plan Summary")
    st.dataframe(action_summary, use_container_width=True, hide_index=True)

st.caption(
    "Risk Tier Boundaries (separate from frozen 0.34 binary threshold): "
    "Low [0.00, 0.20), Medium [0.20, 0.40), High [0.40, 0.65), Critical [0.65, 1.00]. "
    "Rule-based actions exclude protected demographic attributes "
    "and do not claim causal effectiveness."
)

st.subheader("Prioritized Retention Action List")
display_cols = [
    "priority_rank",
    "customer_id",
    "risk_tier",
    "predicted_probability",
    "predicted_churn",
    "priority_score",
    "monthly_charges",
    "illustrative_revenue_exposure",
    "action_code",
    "recommended_action",
    "estimated_intervention_cost_usd",
    "recommendation_rationale",
]
st.dataframe(filtered[display_cols].head(250), use_container_width=True, hide_index=True)
render_download_csv(
    filtered[display_cols],
    filename=f"retentioniq_prioritized_actions_{selected_split}.csv",
    label="Download Prioritized Retention Action List CSV",
)
