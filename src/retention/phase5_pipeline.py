"""Phase 5 orchestration pipeline: SHAP explainability & retention intelligence.

Reuses the existing frozen model artifact (``models/churn_model_pipeline.joblib``) and
existing PostgreSQL ``churn_predictions`` split designations (``train_oof`` and
``test_holdout``). Never retrains models or overwrites Phase 4 artifacts.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from retention.config import MODELS_DIR
from retention.db import (
    get_engine,
    initialize_intelligence_schema,
    load_customer_intelligence,
    load_shap_global_importance,
    query_dataframe,
)
from retention.explainability import (
    build_calibrated_ensemble_explainers,
    compute_global_feature_importance,
    compute_shap_explanations,
    extract_customer_driver_summaries,
)
from retention.predict import load_model_artifact
from retention.retention_intelligence import (
    PROTECTED_OR_DEMOGRAPHIC_COLUMNS,
    PrioritizationConfig,
    RiskTierConfig,
    build_customer_intelligence_table,
    default_campaign_scenarios,
    run_campaign_scenarios,
)

INTELLIGENCE_VERSION = "p5-v1.0.0"
DEFAULT_INTELLIGENCE_DIR = MODELS_DIR / "intelligence"

LOGGER = logging.getLogger(__name__)


def run_phase5(
    output_dir: Path = DEFAULT_INTELLIGENCE_DIR,
    persist_to_db: bool = True,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Generate SHAP explanations, retention intelligence, scenarios, and DB records."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline, metadata = load_model_artifact()
    model_version = str(metadata["model_version"])
    frozen_threshold = float(metadata["selected_threshold"])

    engine = get_engine()
    try:
        customers_df = query_dataframe(
            engine,
            "SELECT * FROM vw_customer_analytics_base ORDER BY customer_id",
        )
        predictions_df = query_dataframe(
            engine,
            """
            SELECT customer_id, model_version, model_name, evaluation_split,
                   predicted_probability, threshold_used, predicted_churn
            FROM churn_predictions
            WHERE model_version = :mv
            ORDER BY evaluation_split, customer_id
            """,
            params={"mv": model_version},
        )
    finally:
        engine.dispose()

    if predictions_df.empty:
        raise RuntimeError(f"No predictions found in churn_predictions for {model_version}.")

    risk_cfg = RiskTierConfig()
    priority_cfg = PrioritizationConfig(
        illustrative_horizon_months=float(
            metadata.get("threshold_cost_assumptions", {}).get("assumed_retention_months", 6.0)
        )
    )

    explainer_bundle = build_calibrated_ensemble_explainers(pipeline)

    split_names = sorted(predictions_df["evaluation_split"].unique().tolist())
    all_intelligence_frames: list[pd.DataFrame] = []
    all_importance_frames: list[pd.DataFrame] = []
    additivity_report: dict[str, float] = {}
    base_values_report: dict[str, float] = {}

    for split_name in split_names:
        split_preds = predictions_df[predictions_df["evaluation_split"] == split_name].copy()
        split_customers = customers_df[
            customers_df["customer_id"].isin(split_preds["customer_id"])
        ].sort_values("customer_id")

        LOGGER.info(
            "Computing raw-margin SHAP explanations for split='%s' (%d customers)...",
            split_name,
            len(split_customers),
        )
        shap_result = compute_shap_explanations(
            pipeline=pipeline,
            df=split_customers,
            explainer_bundle=explainer_bundle,
            batch_size=batch_size,
        )
        additivity_report[split_name] = shap_result.additivity_max_abs_error
        base_values_report[split_name] = shap_result.base_value_raw_margin

        for level in ("original", "transformed"):
            imp_df = compute_global_feature_importance(shap_result, level=level)
            imp_df["model_version"] = model_version
            imp_df["evaluation_split"] = split_name
            imp_df["explanation_space"] = shap_result.explanation_space
            all_importance_frames.append(imp_df)

        driver_df = extract_customer_driver_summaries(shap_result, top_n=3)
        intel_df = build_customer_intelligence_table(
            customers_df=split_customers,
            predictions_df=split_preds,
            driver_summaries_df=driver_df,
            risk_config=risk_cfg,
            priority_config=priority_cfg,
        )
        intel_df["intelligence_version"] = INTELLIGENCE_VERSION
        all_intelligence_frames.append(intel_df)

    full_intel_df = pd.concat(all_intelligence_frames, ignore_index=True)
    full_importance_df = pd.concat(all_importance_frames, ignore_index=True)

    # Simulate campaign scenarios separately on held-out test set for honest illustration
    holdout_df = full_intel_df[full_intel_df["evaluation_split"] == "test_holdout"].copy()
    scenarios = default_campaign_scenarios()
    scenario_df = run_campaign_scenarios(holdout_df, scenarios)
    scenario_df["evaluation_split"] = "test_holdout"

    # Persist reusable artifacts for future Streamlit dashboard (JSON-serialized drivers in CSV)
    csv_intel = full_intel_df.copy()
    for json_col in ("top_risk_drivers", "top_protective_drivers"):
        csv_intel[json_col] = csv_intel[json_col].apply(json.dumps)

    intel_csv_path = output_dir / "customer_retention_intelligence.csv"
    importance_csv_path = output_dir / "shap_global_importance.csv"
    scenarios_csv_path = output_dir / "campaign_scenarios.csv"
    summary_json_path = output_dir / "retention_intelligence_summary.json"

    csv_intel.to_csv(intel_csv_path, index=False)
    full_importance_df.to_csv(importance_csv_path, index=False)
    scenario_df.to_csv(scenarios_csv_path, index=False)

    tier_breakdown = (
        full_intel_df.groupby(["evaluation_split", "risk_tier"], as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            avg_prob=("predicted_probability", "mean"),
            monthly_rev_at_risk=("monthly_revenue_at_risk", "sum"),
            illustrative_exposure=("illustrative_revenue_exposure", "sum"),
            flagged_churn=("predicted_churn", "sum"),
        )
        .to_dict(orient="records")
    )

    action_breakdown = (
        full_intel_df.groupby(
            ["evaluation_split", "action_code", "recommendation_priority"], as_index=False
        )
        .agg(
            customer_count=("customer_id", "count"),
            total_est_cost_usd=("estimated_intervention_cost_usd", "sum"),
        )
        .to_dict(orient="records")
    )

    db_counts: dict[str, Any] = {}
    if persist_to_db:
        engine = get_engine()
        try:
            initialize_intelligence_schema(engine)
            cri_counts = load_customer_intelligence(engine, full_intel_df)
            shap_count = load_shap_global_importance(engine, full_importance_df)
            db_counts = {
                "customer_retention_intelligence": cri_counts,
                "shap_global_importance_rows": shap_count,
            }
        finally:
            engine.dispose()

    summary: dict[str, Any] = {
        "intelligence_version": INTELLIGENCE_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_version": model_version,
        "selected_model": metadata["selected_model"],
        "calibration_method": metadata["calibration_method"],
        "frozen_classification_threshold": frozen_threshold,
        "risk_tier_config": risk_cfg.to_dict(),
        "prioritization_config": {
            "illustrative_horizon_months": priority_cfg.illustrative_horizon_months,
            "probability_weight": priority_cfg.probability_weight,
            "exposure_weight": priority_cfg.exposure_weight,
            "note": (
                "illustrative_revenue_exposure = predicted_probability * monthly_charges * "
                "horizon_months. This is NOT actual realized financial loss."
            ),
        },
        "protected_columns_excluded_from_rules": sorted(PROTECTED_OR_DEMOGRAPHIC_COLUMNS),
        "shap_validation": {
            "explanation_space": "raw_model_margin_log_odds",
            "n_folds_averaged": len(explainer_bundle.explainers),
            "feature_perturbation": explainer_bundle.feature_perturbation,
            "base_value_raw_margin_by_split": {
                k: round(v, 6) for k, v in base_values_report.items()
            },
            "max_additivity_abs_error_by_split": {
                k: float(f"{v:.3e}") for k, v in additivity_report.items()
            },
        },
        "split_counts": {
            s: int((full_intel_df["evaluation_split"] == s).sum()) for s in split_names
        },
        "tier_breakdown": tier_breakdown,
        "action_breakdown": action_breakdown,
        "campaign_scenarios_holdout": scenario_df.to_dict(orient="records"),
        "database_counts": db_counts,
        "output_files": {
            "customer_retention_intelligence_csv": (
                "models/intelligence/customer_retention_intelligence.csv"
            ),
            "shap_global_importance_csv": "models/intelligence/shap_global_importance.csv",
            "campaign_scenarios_csv": "models/intelligence/campaign_scenarios.csv",
            "summary_json": "models/intelligence/retention_intelligence_summary.json",
        },
        "disclaimers": [
            (
                "IBM Telco dataset is a retrospective cross-sectional snapshot, "
                "not a prospective forecast."
            ),
            (
                "SHAP explains average raw margins (log-odds) of the 5 fold XGBoost classifiers, "
                "not calibrated probabilities directly."
            ),
            (
                "Rule-based retention actions are heuristic suggestions "
                "with no causal effectiveness claims."
            ),
            "Campaign simulation outputs are hypothetical scenarios, not validated ROI forecasts.",
        ],
    }

    summary_json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Phase 5 complete. Summary saved to %s", summary_json_path)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = run_phase5(persist_to_db=True)
    LOGGER.info("Phase 5 split counts: %s", summary["split_counts"])
    LOGGER.info(
        "Phase 5 SHAP max additivity error: %s",
        summary["shap_validation"]["max_additivity_abs_error_by_split"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
