"""Page 7 — Model Performance."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from app.charts import _apply_base
from app.data_access import FIGURES_DIR, load_dashboard_data, load_model_metadata
from app.ui import ACCENT_BLUE, ACCENT_CYAN, render_page_header

_customers_df, _intel_df, status = load_dashboard_data()
meta = load_model_metadata()

render_page_header(
    "Model Performance",
    f"Frozen {meta['selected_model']} ({meta['model_version']}) "
    "evaluation from saved training metadata.",
    status,
)

split_sum = meta["split_summary"]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Selected Model", f"{meta['selected_model']} ({meta['calibration_method']})")
m2.metric("Frozen Threshold", f"{meta['selected_threshold']:.2f}")
m3.metric("Train / Held-Out Rows", f"{split_sum['train_rows']:,} / {split_sum['test_rows']:,}")
m4.metric(
    "Held-Out ROC-AUC",
    f"{meta['held_out_test_results_default_0_50']['XGBoost']['roc_auc']:.4f}",
)
m5.metric(
    "Held-Out F1 (thr=0.34)",
    f"{meta['selected_model_test_frozen_threshold']['f1']:.4f}",
)

st.subheader("5-Fold Cross-Validation & Held-Out Test Comparison (Default 0.50)")
cv_rows = []
for model_name, cv_metrics in meta["cv_results"].items():
    test_metrics = meta["held_out_test_results_default_0_50"][model_name]
    cv_rows.append(
        {
            "Model": model_name,
            "CV Avg Precision": cv_metrics["average_precision"],
            "CV ROC-AUC": cv_metrics["roc_auc"],
            "Test Accuracy (0.50)": test_metrics["accuracy"],
            "Test Precision (0.50)": test_metrics["precision"],
            "Test Recall (0.50)": test_metrics["recall"],
            "Test F1 (0.50)": test_metrics["f1"],
            "Test ROC-AUC": test_metrics["roc_auc"],
            "Test Brier": test_metrics["brier_score"],
        }
    )
comp_df = pd.DataFrame(cv_rows)
st.dataframe(comp_df, use_container_width=True, hide_index=True)

c_bar, c_thr = st.columns(2)
with c_bar:
    fig_comp = px.bar(
        comp_df,
        x="Model",
        y=["CV Avg Precision", "Test ROC-AUC"],
        barmode="group",
        color_discrete_sequence=[ACCENT_CYAN, ACCENT_BLUE],
    )
    fig_comp.update_layout(yaxis_title="Score", yaxis_range=[0.0, 1.0])
    st.plotly_chart(
        _apply_base(fig_comp, "Model Comparison (CV Avg Precision & Test ROC-AUC)"),
        use_container_width=True,
    )

with c_thr:
    default_xgb = meta["held_out_test_results_default_0_50"]["XGBoost"]
    frozen_xgb = meta["selected_model_test_frozen_threshold"]
    thr_df = pd.DataFrame(
        [
            {
                "Setting": "Default (0.50)",
                "Accuracy": default_xgb["accuracy"],
                "Precision": default_xgb["precision"],
                "Recall": default_xgb["recall"],
                "F1": default_xgb["f1"],
                "Brier": default_xgb["brier_score"],
            },
            {
                "Setting": "Frozen (0.34)",
                "Accuracy": frozen_xgb["accuracy"],
                "Precision": frozen_xgb["precision"],
                "Recall": frozen_xgb["recall"],
                "F1": frozen_xgb["f1"],
                "Brier": frozen_xgb["brier_score"],
            },
        ]
    )
    st.markdown("**Held-Out Threshold Comparison (Default 0.50 vs Frozen 0.34)**")
    st.dataframe(thr_df, use_container_width=True, hide_index=True)

    cm = frozen_xgb["confusion_matrix"]
    cm_fig = go.Figure(
        data=go.Heatmap(
            z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            x=["Pred Retain (0)", "Pred Churn (1)"],
            y=["Actual Retain (0)", "Actual Churn (1)"],
            text=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            texttemplate="%{text}",
            colorscale=[[0, "#111A2E"], [1, "#0EA5E9"]],
            showscale=False,
        )
    )
    st.plotly_chart(
        _apply_base(cm_fig, "Held-Out Confusion Matrix (Frozen Threshold 0.34)", height=290),
        use_container_width=True,
    )

st.subheader("Saved Phase 4 Evaluation Curves")
fig_pairs = [
    ("ROC Curves", FIGURES_DIR / "roc_curves.png"),
    ("Precision-Recall Curves", FIGURES_DIR / "precision_recall_curves.png"),
    ("Calibration Curves", FIGURES_DIR / "calibration_curves.png"),
    ("Threshold Analysis (OOF)", FIGURES_DIR / "threshold_analysis.png"),
]
fc1, fc2 = st.columns(2)
for idx, (caption, path) in enumerate(fig_pairs):
    target_col = fc1 if idx % 2 == 0 else fc2
    with target_col:
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)
        else:
            st.info(f"Figure not found: {path.name}")

st.subheader("Model Selection Rationale & Limitations")
cv_xgb = meta["cv_results"]["XGBoost"]["average_precision"]
cv_rf = meta["cv_results"]["RandomForest"]["average_precision"]
cv_lr = meta["cv_results"]["LogisticRegression"]["average_precision"]
brier_iso = meta["calibration_oof_brier_scores"]["isotonic"]
brier_raw = meta["calibration_oof_brier_scores"]["none"]
st.markdown(
    f"- **Selection Metric:** `{meta['selection_metric']}` across {meta['cv_folds']}-fold "
    f"stratified CV (`XGBoost = {cv_xgb:.4f}` vs `RandomForest = {cv_rf:.4f}`, "
    f"`LogisticRegression = {cv_lr:.4f}`).\n"
    f"- **Calibration:** `{meta['calibration_method']}` selected on OOF Brier score "
    f"(`{brier_iso:.4f}` vs uncalibrated `{brier_raw:.4f}`).\n"
    "- **Threshold Policy:** Frozen at `0.34` from out-of-fold training data; "
    "never tuned on the held-out test set.\n"
    f"- **Trained At (UTC):** `{meta['trained_at_utc']}`"
)
for lim in meta.get("limitations", []):
    st.warning(lim)
