"""Page 4 — AI Explainability."""

from __future__ import annotations

import streamlit as st
from app.charts import chart_customer_shap_contributions, chart_global_shap_bar
from app.data_access import (
    load_cached_model_and_explainer,
    load_dashboard_data,
    load_shap_global_importance,
)
from app.ui import format_pct, render_page_header

from retention.explainability import compute_shap_explanations, explain_customer

customers_df, intel_df, status = load_dashboard_data()
shap_global_df = load_shap_global_importance()

render_page_header(
    "AI Explainability",
    "Global and customer-level SHAP explanations of the 5-fold XGBoost ensemble.",
    status,
)

with st.expander("How SHAP Works & Important Methodological Distinction", expanded=False):
    st.markdown(
        """
        - **What SHAP measures:** Each feature's contribution pushes the model's prediction higher
          (increases churn risk, shown in red) or lower (protective, shown in green) relative to the
          baseline expectation.
        - **Raw Margin vs. Calibrated Probability:** `shap.TreeExplainer` computes exact additive
          attributions in **raw model margin (log-odds)** space averaged across the 5 fold XGBoost
          classifiers (`base_value + sum(SHAP) = raw_margin`). Final churn probabilities
          pass through non-linear **isotonic calibration** before averaging, so raw-margin
          SHAP values are **not** direct percentage-point changes in calibrated probability.
        - **Ensemble Scope:** Explanations reflect the final 5-fold ensemble average and do not
          reproduce individual out-of-fold calibration curves.
        """
    )

splits = sorted(shap_global_df["evaluation_split"].unique().tolist())
default_idx = splits.index("test_holdout") if "test_holdout" in splits else 0
sel_split = st.selectbox("Evaluation Split for Global Importance", splits, index=default_idx)

g1, g2 = st.columns(2)
orig_imp = shap_global_df[
    (shap_global_df["evaluation_split"] == sel_split)
    & (shap_global_df["feature_level"] == "original")
].sort_values("importance_rank")

trans_imp = shap_global_df[
    (shap_global_df["evaluation_split"] == sel_split)
    & (shap_global_df["feature_level"] == "transformed")
].sort_values("importance_rank")

with g1:
    st.plotly_chart(
        chart_global_shap_bar(
            orig_imp, top_n=15, title=f"Global Business Feature Importance ({sel_split})"
        ),
        use_container_width=True,
    )
with g2:
    st.plotly_chart(
        chart_global_shap_bar(
            trans_imp, top_n=15, title=f"Top Transformed One-Hot Features ({sel_split})"
        ),
        use_container_width=True,
    )

st.divider()
st.subheader("Individual Customer Explanation")

split_intel = intel_df[intel_df["evaluation_split"] == sel_split].sort_values("priority_rank")
cid_options = split_intel["customer_id"].tolist()
selected_cid = st.selectbox("Select Customer ID (sorted by priority rank)", cid_options, index=0)

cust_row_df = customers_df[customers_df["customer_id"] == selected_cid]
intel_row = split_intel[split_intel["customer_id"] == selected_cid].iloc[0]

pipeline, _meta, bundle = load_cached_model_and_explainer()
shap_res = compute_shap_explanations(pipeline, cust_row_df, explainer_bundle=bundle, batch_size=1)
cust_exp = explain_customer(shap_res, selected_cid, top_n=5, level="original")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Calibrated Churn Probability", format_pct(cust_exp["calibrated_probability"] * 100.0))
m2.metric("Risk Tier", str(intel_row["risk_tier"]))
m3.metric("Ensemble Raw Margin (Log-Odds)", f"{cust_exp['raw_margin_prediction']:+.4f}")
m4.metric("Additivity Abs Error", f"{cust_exp['additivity_abs_error']:.2e}")

st.plotly_chart(chart_customer_shap_contributions(cust_exp), use_container_width=True)

d_pos, d_neg = st.columns(2)
with d_pos:
    st.markdown("**Top Risk-Increasing Drivers (+ Log-Odds)**")
    for item in cust_exp["top_risk_drivers"]:
        st.write(f"- **{item['display_name']}**: `{item['shap_value_raw_margin']:+.4f}`")
with d_neg:
    st.markdown("**Top Protective Drivers (- Log-Odds)**")
    for item in cust_exp["top_protective_drivers"]:
        st.write(f"- **{item['display_name']}**: `{item['shap_value_raw_margin']:+.4f}`")
