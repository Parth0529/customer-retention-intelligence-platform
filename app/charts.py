"""Reusable Plotly chart builders with consistent dark-navy RetentionIQ styling."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.ui import ACCENT_BLUE, ACCENT_CYAN, CARD_BG, NAVY_BG, RISK_COLORS

_BASE_LAYOUT: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": CARD_BG,
    "plot_bgcolor": CARD_BG,
    "font": {"color": "#E2E8F0", "family": "sans-serif"},
    "margin": {"l": 45, "r": 20, "t": 48, "b": 42},
    "hoverlabel": {"bgcolor": NAVY_BG, "font_color": "#F8FAFC"},
}


def _apply_base(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(**_BASE_LAYOUT, title={"text": title, "font": {"size": 15}}, height=height)
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig


def chart_risk_distribution(intel_df: pd.DataFrame) -> go.Figure:
    order = ["Low", "Medium", "High", "Critical"]
    counts = intel_df.groupby("risk_tier", as_index=False).agg(
        customers=("customer_id", "count"), exposure=("illustrative_revenue_exposure", "sum")
    )
    counts["risk_tier"] = pd.Categorical(counts["risk_tier"], categories=order, ordered=True)
    counts = counts.sort_values("risk_tier")
    fig = px.bar(
        counts,
        x="risk_tier",
        y="customers",
        color="risk_tier",
        color_discrete_map=RISK_COLORS,
        text="customers",
        custom_data=["exposure"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>Customers: %{y:,}<br>"
            "Illustrative 6m Exposure: $%{customdata[0]:,.0f}<extra></extra>"
        ),
    )
    fig.update_layout(showlegend=False, xaxis_title="Risk Tier", yaxis_title="Customers")
    return _apply_base(fig, "Model-Estimated Customer Risk Distribution")


def chart_churn_by_category(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    x_title: str,
    sort_order: list[str] | None = None,
) -> go.Figure:
    agg = df.groupby(group_col, as_index=False).agg(
        customers=("customer_id", "count"),
        churned=("churn_flag", "sum"),
        avg_monthly=("monthly_charges", "mean"),
    )
    agg["churn_rate_pct"] = (agg["churned"] / agg["customers"] * 100.0).round(2)
    if sort_order is not None:
        agg[group_col] = pd.Categorical(agg[group_col], categories=sort_order, ordered=True)
        agg = agg.sort_values(group_col)
    else:
        agg = agg.sort_values("churn_rate_pct", ascending=False)

    fig = px.bar(
        agg,
        x=group_col,
        y="churn_rate_pct",
        text=agg["churn_rate_pct"].map(lambda v: f"{v:.1f}%"),
        custom_data=["customers", "churned", "avg_monthly"],
        color_discrete_sequence=[ACCENT_CYAN],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>Observed Churn Rate: %{y:.2f}%<br>"
            "Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<br>"
            "Avg Monthly: $%{customdata[2]:.2f}<extra></extra>"
        ),
    )
    fig.update_layout(
        xaxis_title=x_title, yaxis_title="Observed Churn Rate (%)", yaxis_range=[0, 62]
    )
    return _apply_base(fig, title)


def chart_distribution_by_churn(df: pd.DataFrame, col: str, title: str, x_title: str) -> go.Figure:
    plot_df = df.copy()
    plot_df["Churn Status"] = plot_df["churned"].map({True: "Churned", False: "Retained"})
    fig = px.histogram(
        plot_df,
        x=col,
        color="Churn Status",
        barmode="overlay",
        nbins=30,
        opacity=0.68,
        color_discrete_map={"Retained": ACCENT_BLUE, "Churned": "#EF4444"},
    )
    fig.update_layout(xaxis_title=x_title, yaxis_title="Customers")
    return _apply_base(fig, title)


def chart_churn_heatmap(df: pd.DataFrame, row_col: str, col_col: str, title: str) -> go.Figure:
    pivot_rate = (
        df.pivot_table(index=row_col, columns=col_col, values="churn_flag", aggfunc="mean") * 100.0
    ).round(1)
    fig = px.imshow(
        pivot_rate,
        text_auto=".1f",
        color_continuous_scale=["#0F172A", "#0EA5E9", "#F59E0B", "#EF4444"],
        aspect="auto",
    )
    fig.update_layout(coloraxis_colorbar_title="Churn %")
    return _apply_base(fig, title, height=340)


def chart_global_shap_bar(
    importance_df: pd.DataFrame, top_n: int = 15, title: str = ""
) -> go.Figure:
    top_df = importance_df.head(top_n).iloc[::-1]
    fig = px.bar(
        top_df,
        x="mean_abs_shap",
        y="display_name"
        if "display_name" in top_df.columns and top_df["feature_level"].iloc[0] == "original"
        else "feature_name",
        orientation="h",
        custom_data=["mean_shap", "pct_of_total_abs_shap"],
        color_discrete_sequence=[ACCENT_CYAN],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>Mean |SHAP| (log-odds): %{x:.4f}<br>"
            "Mean Signed SHAP: %{customdata[0]:+.4f}<br>"
            "Share of Total |SHAP|: %{customdata[1]:.1f}%<extra></extra>"
        )
    )
    fig.update_layout(
        xaxis_title="Mean |SHAP| (Raw Margin / Log-Odds)",
        yaxis_title="",
    )
    return _apply_base(fig, title or "Global Feature Importance (Raw-Margin SHAP)", height=440)


def chart_customer_shap_contributions(explanation: dict[str, Any]) -> go.Figure:
    drivers = explanation["top_risk_drivers"] + explanation["top_protective_drivers"]
    if not drivers:
        fig = go.Figure()
        return _apply_base(fig, "No SHAP Drivers Available", height=320)

    df = pd.DataFrame(drivers).sort_values("shap_value_raw_margin", ascending=True)
    colors = ["#EF4444" if v > 0 else "#10B981" for v in df["shap_value_raw_margin"]]
    fig = go.Figure(
        go.Bar(
            x=df["shap_value_raw_margin"],
            y=df["display_name"],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>SHAP (log-odds): %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_color="#64748B", line_width=1.2)
    fig.update_layout(
        xaxis_title="SHAP Contribution to Raw Margin (Log-Odds)",
        yaxis_title="",
    )
    return _apply_base(
        fig,
        f"Customer {explanation['customer_id']} — Top Risk & Protective Drivers (Raw Margin)",
        height=380,
    )


def chart_sensitivity_curve(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_title: str,
    y_title: str,
    title: str,
) -> go.Figure:
    fig = px.line(df, x=x_col, y=y_col, markers=True, color_discrete_sequence=[ACCENT_CYAN])
    fig.add_hline(y=0.0, line_dash="dot", line_color="#94A3B8")
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    return _apply_base(fig, title, height=340)
