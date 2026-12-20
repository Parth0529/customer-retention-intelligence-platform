"""Page 6 — Retention Campaign Simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from app.charts import chart_sensitivity_curve
from app.data_access import load_dashboard_data
from app.ui import format_currency, render_download_csv, render_page_header

from retention.retention_intelligence import (
    CampaignConfig,
    default_campaign_scenarios,
    run_campaign_scenarios,
    simulate_campaign,
)

_customers_df, intel_df, status = load_dashboard_data()
render_page_header(
    "Retention Campaign Simulator",
    "Hypothetical, assumption-based budget & ROI scenario modeling (not a validated forecast).",
    status,
)

st.warning(
    "**Hypothetical Scenario Disclaimer:** All campaign outputs below are mathematical "
    "what-if scenarios derived from user-supplied save-rate and cost assumptions. "
    "They are not validated prospective forecasts or measured causal financial returns."
)

splits = sorted(intel_df["evaluation_split"].unique().tolist())
default_idx = splits.index("test_holdout") if "test_holdout" in splits else 0

c_ctrl1, c_ctrl2 = st.columns(2)
with c_ctrl1:
    sel_split = st.selectbox("Customer Split", splits, index=default_idx)
    budget = st.slider(
        "Campaign Budget ($)", min_value=1000, max_value=100000, value=20000, step=1000
    )
    cost_mode = st.radio(
        "Intervention Cost Mode",
        ["Fixed Cost per Customer", "Rule-Based Recommended Cost"],
        horizontal=True,
    )
    flat_cost = st.slider(
        "Fixed Cost per Contact ($)",
        min_value=5,
        max_value=150,
        value=40,
        step=5,
        disabled=(cost_mode == "Rule-Based Recommended Cost"),
    )

with c_ctrl2:
    save_rate_pct = st.slider("Assumed Save Rate (%)", min_value=1, max_value=60, value=25, step=1)
    retention_months = st.slider(
        "Assumed Retention Duration (Months)", min_value=1, max_value=24, value=6, step=1
    )
    target_tiers = st.multiselect(
        "Eligible Risk Tiers",
        ["Low", "Medium", "High", "Critical"],
        default=["High", "Critical"],
    )
    rank_by = st.selectbox(
        "Prioritization Ranking Metric",
        [
            "illustrative_revenue_exposure",
            "priority_score",
            "predicted_probability",
            "monthly_revenue_at_risk",
        ],
    )

split_df = intel_df[intel_df["evaluation_split"] == sel_split].copy()

if not target_tiers:
    st.info("Select at least one eligible risk tier to run the simulation.")
    st.stop()

cfg = CampaignConfig(
    name="Interactive Scenario",
    contact_budget_usd=float(budget),
    intervention_cost_usd=None if cost_mode == "Rule-Based Recommended Cost" else float(flat_cost),
    use_recommended_cost=(cost_mode == "Rule-Based Recommended Cost"),
    assumed_save_rate=float(save_rate_pct) / 100.0,
    retention_months=float(retention_months),
    target_tiers=tuple(target_tiers),
    rank_by=rank_by,
)
sim_res = simulate_campaign(split_df, cfg)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Targeted Customers", f"{sim_res['targeted_customers']:,} / {sim_res['eligible_customers']:,}"
)
k2.metric("Campaign Spend", format_currency(float(sim_res["total_campaign_cost_usd"])))
k3.metric("Expected Saved Customers", f"{sim_res['expected_saved_customers']:.1f}")
k4.metric(
    "Hypothetical Gross Retained", format_currency(float(sim_res["gross_retained_revenue_usd"]))
)

k5, k6, k7, k8 = st.columns(4)
k5.metric("Hypothetical Net Benefit", format_currency(float(sim_res["net_benefit_usd"])))
k6.metric(
    "Hypothetical ROI", f"{sim_res['roi_pct']:.1f}%" if sim_res["roi_pct"] is not None else "N/A"
)
k7.metric(
    "Break-Even Save Rate",
    f"{sim_res['break_even_save_rate'] * 100.0:.2f}%"
    if sim_res["break_even_save_rate"] is not None
    else "N/A",
)
k8.metric(
    "Break-Even Months",
    f"{sim_res['break_even_retention_months']:.2f} mo"
    if sim_res["break_even_retention_months"] is not None
    else "N/A",
)

# Sensitivity Curves
budget_grid = [2500, 5000, 10000, 15000, 20000, 30000, 40000, 50000]
budget_rows = [
    simulate_campaign(
        split_df,
        CampaignConfig(
            name=f"B-{b}",
            contact_budget_usd=float(b),
            intervention_cost_usd=cfg.intervention_cost_usd,
            use_recommended_cost=cfg.use_recommended_cost,
            assumed_save_rate=cfg.assumed_save_rate,
            retention_months=cfg.retention_months,
            target_tiers=cfg.target_tiers,
            rank_by=cfg.rank_by,
        ),
    )
    for b in budget_grid
]
budget_sens_df = pd.DataFrame(budget_rows)

save_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
save_rows = [
    simulate_campaign(
        split_df,
        CampaignConfig(
            name=f"S-{s}",
            contact_budget_usd=cfg.contact_budget_usd,
            intervention_cost_usd=cfg.intervention_cost_usd,
            use_recommended_cost=cfg.use_recommended_cost,
            assumed_save_rate=s,
            retention_months=cfg.retention_months,
            target_tiers=cfg.target_tiers,
            rank_by=cfg.rank_by,
        ),
    )
    for s in save_grid
]
save_sens_df = pd.DataFrame(save_rows)
save_sens_df["assumed_save_rate_pct"] = save_sens_df["assumed_save_rate"] * 100.0

s_col1, s_col2 = st.columns(2)
with s_col1:
    st.plotly_chart(
        chart_sensitivity_curve(
            budget_sens_df,
            "contact_budget_usd",
            "net_benefit_usd",
            "Budget ($)",
            "Hypothetical Net Benefit ($)",
            "Budget Sensitivity (Hypothetical Net Benefit)",
        ),
        use_container_width=True,
    )
with s_col2:
    st.plotly_chart(
        chart_sensitivity_curve(
            save_sens_df,
            "assumed_save_rate_pct",
            "net_benefit_usd",
            "Assumed Save Rate (%)",
            "Hypothetical Net Benefit ($)",
            "Save-Rate Sensitivity (Hypothetical Net Benefit)",
        ),
        use_container_width=True,
    )

st.subheader("Standard Scenario Comparison (Conservative / Base / Optimistic)")
scenarios_df = run_campaign_scenarios(split_df, default_campaign_scenarios())
st.dataframe(scenarios_df, use_container_width=True, hide_index=True)

export_df = pd.concat([pd.DataFrame([sim_res]), scenarios_df], ignore_index=True)
render_download_csv(
    export_df,
    filename=f"retentioniq_campaign_simulation_{sel_split}.csv",
    label="Download Simulation Results CSV",
)
