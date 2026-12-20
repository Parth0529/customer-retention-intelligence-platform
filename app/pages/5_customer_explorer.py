"""Page 5 — Customer Explorer & New-Customer Scoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from app.charts import chart_customer_shap_contributions
from app.data_access import (
    load_cached_model_and_explainer,
    load_dashboard_data,
    validate_new_customer_inputs,
)
from app.ui import format_currency, format_pct, render_page_header

from retention.explainability import compute_shap_explanations, explain_customer
from retention.predict import predict_churn
from retention.retention_intelligence import assign_risk_tier, recommend_retention_action

customers_df, intel_df, status = load_dashboard_data()
render_page_header(
    "Customer Explorer",
    "Inspect individual customer records or score a prospective profile "
    "using all 19 model features.",
    status,
)

tab_lookup, tab_new = st.tabs(["Existing Customer Lookup", "New Customer Scoring (19 Features)"])

with tab_lookup:
    search_text = st.text_input(
        "Search Customer ID (exact or partial)", placeholder="e.g. 7590-VHVEG"
    )
    all_cids = customers_df["customer_id"].tolist()
    if search_text.strip():
        matches = [c for c in all_cids if search_text.strip().upper() in c.upper()]
    else:
        matches = all_cids[:200]

    if not matches:
        st.warning("No matching customer IDs found.")
    else:
        selected_cid = st.selectbox("Select Customer", matches, index=0)
        cust_row_df = customers_df[customers_df["customer_id"] == selected_cid]
        cust_row = cust_row_df.iloc[0]
        intel_match = intel_df[intel_df["customer_id"] == selected_cid]
        intel_row = intel_match.iloc[0]

        st.markdown(
            '<div class="rq-section-label">Observed Profile & Billing (Historical Snapshot)</div>',
            unsafe_allow_html=True,
        )
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Customer ID", str(cust_row["customer_id"]))
        o2.metric("Observed Churn", "Churned" if bool(cust_row["churned"]) else "Retained")
        o3.metric("Tenure", f"{int(cust_row['tenure_months'])} mo")
        o4.metric("Monthly Charges", format_currency(float(cust_row["monthly_charges"])))
        o5.metric("Total Charges", format_currency(float(cust_row["total_charges"])))

        st.markdown(
            '<div class="rq-section-label" style="margin-top:0.8rem;">'
            "Model Risk & Recommended Action</div>",
            unsafe_allow_html=True,
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric(
            "Calibrated Churn Score", format_pct(float(intel_row["predicted_probability"]) * 100.0)
        )
        r2.metric("Risk Tier", str(intel_row["risk_tier"]))
        r3.metric("Evaluation Split", str(intel_row["evaluation_split"]))
        r4.metric(
            "Est. Action Cost", format_currency(float(intel_row["estimated_intervention_cost_usd"]))
        )

        st.info(
            f"**Recommended Action (`{intel_row['action_code']}` — "
            f"{intel_row['recommendation_priority']}):** "
            f"{intel_row['recommended_action']}\n\n"
            f"*Rationale:* {intel_row['recommendation_rationale']}"
        )

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**Billing & Account Attributes**")
            st.json(
                {
                    "contract_type": str(cust_row["contract_type"]),
                    "payment_method": str(cust_row["payment_method"]),
                    "paperless_billing": bool(cust_row["paperless_billing"]),
                }
            )
        with p_col2:
            st.markdown("**Subscribed Services**")
            st.json(
                {
                    "phone_service": str(cust_row["phone_service"]),
                    "multiple_lines": str(cust_row["multiple_lines"]),
                    "internet_service": str(cust_row["internet_service"]),
                    "online_security": str(cust_row["online_security"]),
                    "online_backup": str(cust_row["online_backup"]),
                    "device_protection": str(cust_row["device_protection"]),
                    "tech_support": str(cust_row["tech_support"]),
                    "streaming_tv": str(cust_row["streaming_tv"]),
                    "streaming_movies": str(cust_row["streaming_movies"]),
                }
            )

        pipeline, _meta, bundle = load_cached_model_and_explainer()
        shap_res = compute_shap_explanations(
            pipeline, cust_row_df, explainer_bundle=bundle, batch_size=1
        )
        cust_exp = explain_customer(shap_res, selected_cid, top_n=5)
        st.plotly_chart(chart_customer_shap_contributions(cust_exp), use_container_width=True)

with tab_new:
    st.caption(
        "Scores a hypothetical customer profile using the frozen calibrated XGBoost pipeline "
        "(threshold `0.34`). Service dependencies are validated automatically."
    )
    with st.form("new_customer_scoring_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure_months = st.number_input("Tenure (months)", min_value=0, max_value=120, value=6)
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=1.0, max_value=500.0, value=85.0, step=1.0
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=20000.0, value=510.0, step=10.0
            )
            contract_type = st.selectbox(
                "Contract Type", ["Month-to-month", "One year", "Two year"]
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            paperless_billing = st.checkbox("Paperless Billing", value=True)

        with c2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No phone service"]
                if phone_service == "No"
                else ["No", "Yes", "No phone service"],
                index=0,
            )
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            addon_choices = (
                ["No internet service"]
                if internet_service == "No"
                else ["No", "Yes", "No internet service"]
            )
            online_security = st.selectbox("Online Security", addon_choices)
            online_backup = st.selectbox("Online Backup", addon_choices)
            device_protection = st.selectbox("Device Protection", addon_choices)

        with c3:
            tech_support = st.selectbox("Tech Support", addon_choices)
            streaming_tv = st.selectbox("Streaming TV", addon_choices)
            streaming_movies = st.selectbox("Streaming Movies", addon_choices)
            gender = st.selectbox("Gender (Model Input Only)", ["Female", "Male"])
            is_senior_citizen = st.checkbox("Senior Citizen (Model Input Only)", value=False)
            has_partner = st.checkbox("Has Partner (Model Input Only)", value=False)
            has_dependents = st.checkbox("Has Dependents (Model Input Only)", value=False)

        submitted = st.form_submit_button("Score Customer Profile", type="primary")

    if submitted:
        payload = {
            "customer_id": "PROSPECT-PREVIEW",
            "tenure_months": int(tenure_months),
            "monthly_charges": float(monthly_charges),
            "total_charges": float(total_charges),
            "is_senior_citizen": bool(is_senior_citizen),
            "has_partner": bool(has_partner),
            "has_dependents": bool(has_dependents),
            "paperless_billing": bool(paperless_billing),
            "gender": gender,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract_type": contract_type,
            "payment_method": payment_method,
        }
        validation_errors = validate_new_customer_inputs(payload)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
        else:
            pipeline, meta, bundle = load_cached_model_and_explainer()
            thr = float(meta["selected_threshold"])
            input_df = pd.DataFrame([payload])
            pred_df = predict_churn(pipeline, input_df, threshold=thr)
            prob = float(pred_df["predicted_probability"].iloc[0])
            pred_flag = int(pred_df["predicted_churn"].iloc[0])
            tier = str(assign_risk_tier([prob]).iloc[0])
            rec = recommend_retention_action(payload, risk_tier=tier)

            shap_res = compute_shap_explanations(
                pipeline, input_df, explainer_bundle=bundle, batch_size=1
            )
            cust_exp = explain_customer(shap_res, "PROSPECT-PREVIEW", top_n=5)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Calibrated Churn Probability", format_pct(prob * 100.0))
            s2.metric("Classification (thr = 0.34)", "Churn Risk" if pred_flag == 1 else "Retain")
            s3.metric("Risk Tier", tier)
            s4.metric("Raw Margin (Log-Odds)", f"{cust_exp['raw_margin_prediction']:+.4f}")

            st.info(
                f"**Recommended Action (`{rec.action_code}`):** {rec.recommended_action} "
                f"(Est. Cost: {format_currency(rec.estimated_intervention_cost_usd)})\n\n"
                f"*Rationale:* {rec.rationale} *(Demographic fields excluded from rules.)*"
            )
            st.plotly_chart(chart_customer_shap_contributions(cust_exp), use_container_width=True)
