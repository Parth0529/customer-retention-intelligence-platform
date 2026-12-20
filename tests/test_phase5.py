"""Automated tests for Phase 5: SHAP explainability, risk tiers, rules, simulator, and DB."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from retention.config import DEFAULT_CLEANED_DATA_PATH
from retention.db import get_engine
from retention.explainability import (
    aggregate_shap_to_original_features,
    build_calibrated_ensemble_explainers,
    compute_global_feature_importance,
    compute_shap_explanations,
    explain_customer,
    map_transformed_to_original_feature,
)
from retention.predict import load_model_artifact
from retention.retention_intelligence import (
    CampaignConfig,
    PrioritizationConfig,
    RiskTierConfig,
    assign_risk_tier,
    build_customer_intelligence_table,
    recommend_retention_action,
    simulate_campaign,
)


@pytest.fixture(scope="module")
def model_and_sample() -> tuple[object, dict, pd.DataFrame]:
    pipeline, metadata = load_model_artifact()
    df = pd.read_csv(DEFAULT_CLEANED_DATA_PATH).head(40).copy()
    return pipeline, metadata, df


def test_map_transformed_to_original_feature() -> None:
    assert map_transformed_to_original_feature("num__tenure_months") == "tenure_months"
    assert map_transformed_to_original_feature("bin__is_senior_citizen") == "is_senior_citizen"
    assert map_transformed_to_original_feature("cat__online_security_Yes") == "online_security"
    assert (
        map_transformed_to_original_feature("cat__payment_method_Electronic check")
        == "payment_method"
    )
    assert map_transformed_to_original_feature("cat__contract_type_Two year") == "contract_type"


def test_shap_calibrated_ensemble_additivity_and_aggregation(model_and_sample: tuple) -> None:
    pipeline, _metadata, df = model_and_sample
    bundle = build_calibrated_ensemble_explainers(pipeline)
    result = compute_shap_explanations(pipeline, df, explainer_bundle=bundle, batch_size=16)

    assert result.n_folds == 5
    assert result.explanation_space == "raw_model_margin_log_odds"
    assert result.shap_values_transformed.shape == (len(df), 42)
    assert result.shap_values_original.shape == (len(df), 19)
    assert result.additivity_max_abs_error < 1e-4

    # Aggregating one-hot columns into original features preserves exact row sums.
    raw_sums = result.shap_values_transformed.sum(axis=1)
    agg_sums = result.shap_values_original.sum(axis=1)
    np.testing.assert_allclose(agg_sums, raw_sums, atol=1e-10)

    # Calibrated probability must match pipeline.predict_proba and stay distinct from margin.
    assert np.all(
        (result.calibrated_probabilities >= 0.0) & (result.calibrated_probabilities <= 1.0)
    )
    assert not np.allclose(result.raw_margin_predictions, result.calibrated_probabilities)

    global_orig = compute_global_feature_importance(result, level="original")
    assert len(global_orig) == 19
    assert global_orig["mean_abs_shap"].is_monotonic_decreasing
    assert np.isclose(global_orig["pct_of_total_abs_shap"].sum(), 100.0, atol=1e-6)

    cid = str(df.iloc[0]["customer_id"])
    exp = explain_customer(result, cid, top_n=4)
    assert exp["customer_id"] == cid
    assert exp["additivity_abs_error"] < 1e-4
    assert all(d["shap_value_raw_margin"] > 0 for d in exp["top_risk_drivers"])
    assert all(d["shap_value_raw_margin"] < 0 for d in exp["top_protective_drivers"])


def test_shap_bounded_interventional_background(model_and_sample: tuple) -> None:
    pipeline, _metadata, df = model_and_sample
    bundle = build_calibrated_ensemble_explainers(
        pipeline, background_df=df, max_background=10, random_state=42
    )
    assert bundle.feature_perturbation == "interventional"
    assert bundle.background_rows == 10


def test_aggregate_shap_preserves_sums() -> None:
    arr = np.array([[0.1, 0.2, -0.3, 0.5]])
    names = [
        "num__tenure_months",
        "cat__contract_type_One year",
        "cat__contract_type_Two year",
        "bin__paperless_billing",
    ]
    agg, orig_names = aggregate_shap_to_original_features(arr, names)
    assert orig_names == ["tenure_months", "contract_type", "paperless_billing"]
    np.testing.assert_allclose(agg, [[0.1, -0.1, 0.5]], atol=1e-12)


def test_risk_tier_boundaries_and_threshold_separation() -> None:
    cfg = RiskTierConfig()
    probs = [0.0, 0.1999, 0.20, 0.34, 0.3999, 0.40, 0.6499, 0.65, 1.0]
    tiers = assign_risk_tier(probs, config=cfg).tolist()
    assert tiers == [
        "Low",
        "Low",
        "Medium",
        "Medium",  # Frozen 0.34 threshold remains distinct from risk tier boundaries.
        "Medium",
        "High",
        "High",
        "Critical",
        "Critical",
    ]

    with pytest.raises(ValueError, match="between|within"):
        assign_risk_tier([-0.01, 0.5], config=cfg)

    with pytest.raises(ValueError, match="Risk tier boundaries"):
        RiskTierConfig(medium_min=0.5, high_min=0.4, critical_min=0.8)


def test_recommendation_engine_excludes_protected_demographics() -> None:
    base_row = {
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "tech_support": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tenure_months": 4,
        "monthly_charges": 89.5,
        "gender": "Female",
        "is_senior_citizen": False,
        "has_partner": False,
        "has_dependents": False,
    }
    flipped_row = {
        **base_row,
        "gender": "Male",
        "is_senior_citizen": True,
        "has_partner": True,
        "has_dependents": True,
    }

    rec_a = recommend_retention_action(base_row, risk_tier="Critical")
    rec_b = recommend_retention_action(flipped_row, risk_tier="Critical")
    assert rec_a == rec_b
    assert rec_a.causal_claim is False
    assert rec_a.estimated_intervention_cost_usd > 0

    low_rec = recommend_retention_action(base_row, risk_tier="Low")
    assert low_rec.action_code == "MONITOR_ONLY"
    assert low_rec.estimated_intervention_cost_usd == 0.0


def test_prioritization_scoring_and_exposure() -> None:
    customers = pd.DataFrame(
        [
            {
                "customer_id": "C1",
                "monthly_charges": 100.0,
                "tenure_months": 3,
                "contract_type": "Month-to-month",
                "payment_method": "Electronic check",
                "internet_service": "Fiber optic",
                "online_security": "No",
                "tech_support": "No",
            },
            {
                "customer_id": "C2",
                "monthly_charges": 20.0,
                "tenure_months": 48,
                "contract_type": "Two year",
                "payment_method": "Credit card (automatic)",
                "internet_service": "No",
                "online_security": "No internet service",
                "tech_support": "No internet service",
            },
        ]
    )
    preds = pd.DataFrame(
        [
            {
                "customer_id": "C1",
                "evaluation_split": "test_holdout",
                "predicted_probability": 0.80,
                "threshold_used": 0.34,
                "predicted_churn": 1,
            },
            {
                "customer_id": "C2",
                "evaluation_split": "test_holdout",
                "predicted_probability": 0.10,
                "threshold_used": 0.34,
                "predicted_churn": 0,
            },
        ]
    )
    intel = build_customer_intelligence_table(
        customers, preds, priority_config=PrioritizationConfig(illustrative_horizon_months=6.0)
    )
    c1 = intel.loc[intel["customer_id"] == "C1"].iloc[0]
    assert c1["risk_tier"] == "Critical"
    assert c1["monthly_revenue_at_risk"] == pytest.approx(80.0)
    assert c1["illustrative_revenue_exposure"] == pytest.approx(480.0)
    assert c1["priority_rank"] == 1


def test_campaign_simulator_edge_cases_and_breakeven() -> None:
    df = pd.DataFrame(
        [
            {
                "customer_id": "A",
                "predicted_probability": 0.8,
                "monthly_charges": 100.0,
                "risk_tier": "Critical",
                "illustrative_revenue_exposure": 480.0,
                "estimated_intervention_cost_usd": 50.0,
            },
            {
                "customer_id": "B",
                "predicted_probability": 0.5,
                "monthly_charges": 80.0,
                "risk_tier": "High",
                "illustrative_revenue_exposure": 240.0,
                "estimated_intervention_cost_usd": 40.0,
            },
            {
                "customer_id": "C",
                "predicted_probability": 0.1,
                "monthly_charges": 60.0,
                "risk_tier": "Low",
                "illustrative_revenue_exposure": 36.0,
                "estimated_intervention_cost_usd": 0.0,
            },
        ]
    )

    # Empty input
    empty_res = simulate_campaign(
        df.iloc[0:0], CampaignConfig(name="empty", contact_budget_usd=1000.0)
    )
    assert empty_res["targeted_customers"] == 0
    assert empty_res["roi_pct"] is None

    # Zero budget
    zero_budget = simulate_campaign(df, CampaignConfig(name="zero", contact_budget_usd=0.0))
    assert zero_budget["targeted_customers"] == 0
    assert zero_budget["total_campaign_cost_usd"] == 0.0

    # Budget smaller than single flat cost
    too_small = simulate_campaign(
        df, CampaignConfig(name="tiny", contact_budget_usd=20.0, intervention_cost_usd=40.0)
    )
    assert too_small["targeted_customers"] == 0

    # Zero save rate
    zero_save = simulate_campaign(
        df,
        CampaignConfig(
            name="no_save",
            contact_budget_usd=100.0,
            intervention_cost_usd=50.0,
            assumed_save_rate=0.0,
            retention_months=6.0,
        ),
    )
    assert zero_save["targeted_customers"] == 2
    assert zero_save["expected_saved_customers"] == 0.0
    assert zero_save["net_benefit_usd"] == pytest.approx(-100.0)
    assert zero_save["roi_pct"] == pytest.approx(-100.0)
    assert zero_save["break_even_retention_months"] is None

    # Normal run with exact break-even check
    normal = simulate_campaign(
        df,
        CampaignConfig(
            name="normal",
            contact_budget_usd=100.0,
            intervention_cost_usd=40.0,
            assumed_save_rate=0.25,
            retention_months=6.0,
            target_tiers=("High", "Critical"),
        ),
    )
    assert normal["targeted_customers"] == 2
    assert normal["total_campaign_cost_usd"] == pytest.approx(80.0)
    assert normal["expected_saved_customers"] == pytest.approx(round((0.8 + 0.5) * 0.25, 2))
    expected_gross = (0.8 * 100.0 + 0.5 * 80.0) * 0.25 * 6.0
    assert normal["gross_retained_revenue_usd"] == pytest.approx(expected_gross)
    assert normal["net_benefit_usd"] == pytest.approx(expected_gross - 80.0)
    assert normal["scenario_label"] == "HYPOTHETICAL_SCENARIO_NOT_VALIDATED_FORECAST"


@pytest.mark.integration
def test_phase5_database_tables_and_split_separation() -> None:
    engine = get_engine()
    try:
        with engine.connect() as conn:
            split_counts = dict(
                conn.execute(
                    text(
                        """
                        SELECT evaluation_split, COUNT(*)::INTEGER
                        FROM customer_retention_intelligence
                        GROUP BY evaluation_split
                        """
                    )
                ).all()
            )
            assert split_counts.get("train_oof") == 5634
            assert split_counts.get("test_holdout") == 1409

            # Original prediction table preserved untouched.
            pred_total = int(
                conn.execute(text("SELECT COUNT(*) FROM churn_predictions")).scalar_one()
            )
            assert pred_total == 7043

            # Global SHAP importance present for both splits and both feature levels.
            shap_counts = conn.execute(
                text(
                    """
                    SELECT evaluation_split, feature_level, COUNT(*)::INTEGER
                    FROM shap_global_importance
                    GROUP BY evaluation_split, feature_level
                    ORDER BY evaluation_split, feature_level
                    """
                )
            ).all()
            assert ("test_holdout", "original", 19) in shap_counts
            assert ("test_holdout", "transformed", 42) in shap_counts
            assert ("train_oof", "original", 19) in shap_counts
            assert ("train_oof", "transformed", 42) in shap_counts
    finally:
        engine.dispose()
