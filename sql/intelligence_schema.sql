-- Customer Retention Intelligence Platform — Phase 5 Intelligence Schema
-- Versioned, additive, idempotent DDL. Preserves all existing tables, views, and rows.
-- Distinguishes evaluation_split ('train_oof', 'test_holdout', 'in_sample') so
-- held-out scores are never conflated with out-of-fold or in-sample scores.

CREATE TABLE IF NOT EXISTS customer_retention_intelligence (
    customer_id                     TEXT           NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    model_version                   TEXT           NOT NULL,
    evaluation_split                TEXT           NOT NULL CHECK (
        evaluation_split IN ('train_oof', 'test_holdout', 'in_sample')
    ),
    intelligence_version            TEXT           NOT NULL,
    predicted_probability           NUMERIC(8, 6)  NOT NULL CHECK (
        predicted_probability >= 0.0 AND predicted_probability <= 1.0
    ),
    threshold_used                  NUMERIC(5, 4)  NOT NULL CHECK (
        threshold_used >= 0.0 AND threshold_used <= 1.0
    ),
    predicted_churn                 SMALLINT       NOT NULL CHECK (predicted_churn IN (0, 1)),
    risk_tier                       TEXT           NOT NULL CHECK (
        risk_tier IN ('Low', 'Medium', 'High', 'Critical')
    ),
    monthly_revenue_at_risk         NUMERIC(12, 2) NOT NULL CHECK (monthly_revenue_at_risk >= 0.0),
    illustrative_revenue_exposure   NUMERIC(12, 2) NOT NULL CHECK (illustrative_revenue_exposure >= 0.0),
    exposure_horizon_months         NUMERIC(5, 2)  NOT NULL CHECK (exposure_horizon_months > 0.0),
    priority_score                  NUMERIC(6, 2)  NOT NULL CHECK (
        priority_score >= 0.0 AND priority_score <= 100.0
    ),
    priority_rank                   INTEGER        NOT NULL CHECK (priority_rank >= 1),
    action_code                     TEXT           NOT NULL,
    recommended_action              TEXT           NOT NULL,
    recommendation_rationale        TEXT           NOT NULL,
    recommendation_priority         TEXT           NOT NULL CHECK (
        recommendation_priority IN ('Low', 'Medium', 'High', 'Critical')
    ),
    estimated_intervention_cost_usd NUMERIC(10, 2) NOT NULL CHECK (
        estimated_intervention_cost_usd >= 0.0
    ),
    action_driver                   TEXT           NOT NULL,
    raw_margin_logit                DOUBLE PRECISION,
    raw_uncalibrated_probability    NUMERIC(8, 6),
    top_risk_drivers                JSONB          NOT NULL DEFAULT '[]'::jsonb,
    top_protective_drivers          JSONB          NOT NULL DEFAULT '[]'::jsonb,
    generated_at                    TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    PRIMARY KEY (customer_id, model_version, evaluation_split, intelligence_version)
);

CREATE INDEX IF NOT EXISTS idx_cri_split_tier
    ON customer_retention_intelligence (model_version, evaluation_split, risk_tier);

CREATE INDEX IF NOT EXISTS idx_cri_priority_rank
    ON customer_retention_intelligence (model_version, evaluation_split, priority_rank);

CREATE INDEX IF NOT EXISTS idx_cri_action_code
    ON customer_retention_intelligence (action_code);

CREATE TABLE IF NOT EXISTS shap_global_importance (
    model_version          TEXT             NOT NULL,
    evaluation_split       TEXT             NOT NULL CHECK (
        evaluation_split IN ('train_oof', 'test_holdout', 'in_sample')
    ),
    feature_level          TEXT             NOT NULL CHECK (
        feature_level IN ('original', 'transformed')
    ),
    feature_name           TEXT             NOT NULL,
    original_feature       TEXT             NOT NULL,
    display_name           TEXT             NOT NULL,
    importance_rank        INTEGER          NOT NULL CHECK (importance_rank >= 1),
    mean_abs_shap          DOUBLE PRECISION NOT NULL CHECK (mean_abs_shap >= 0.0),
    mean_shap              DOUBLE PRECISION NOT NULL,
    pct_of_total_abs_shap  DOUBLE PRECISION NOT NULL CHECK (pct_of_total_abs_shap >= 0.0),
    explanation_space      TEXT             NOT NULL DEFAULT 'raw_model_margin_log_odds',
    generated_at           TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (model_version, evaluation_split, feature_level, feature_name)
);

CREATE INDEX IF NOT EXISTS idx_shap_global_split_level
    ON shap_global_importance (model_version, evaluation_split, feature_level, importance_rank);

CREATE OR REPLACE VIEW vw_retention_intelligence_summary AS
SELECT
    model_version,
    intelligence_version,
    evaluation_split,
    risk_tier,
    COUNT(*)::INTEGER AS customer_count,
    ROUND(AVG(predicted_probability)::NUMERIC, 4) AS avg_predicted_probability,
    ROUND(SUM(monthly_revenue_at_risk)::NUMERIC, 2) AS total_monthly_revenue_at_risk,
    ROUND(SUM(illustrative_revenue_exposure)::NUMERIC, 2) AS total_illustrative_exposure,
    ROUND(SUM(estimated_intervention_cost_usd)::NUMERIC, 2) AS total_est_intervention_cost,
    SUM(predicted_churn)::INTEGER AS flagged_churn_count
FROM customer_retention_intelligence
GROUP BY model_version, intelligence_version, evaluation_split, risk_tier;

CREATE OR REPLACE VIEW vw_retention_action_summary AS
SELECT
    model_version,
    intelligence_version,
    evaluation_split,
    action_code,
    recommended_action,
    recommendation_priority,
    COUNT(*)::INTEGER AS customer_count,
    ROUND(AVG(predicted_probability)::NUMERIC, 4) AS avg_predicted_probability,
    ROUND(SUM(illustrative_revenue_exposure)::NUMERIC, 2) AS total_illustrative_exposure,
    ROUND(SUM(estimated_intervention_cost_usd)::NUMERIC, 2) AS total_est_intervention_cost
FROM customer_retention_intelligence
GROUP BY
    model_version,
    intelligence_version,
    evaluation_split,
    action_code,
    recommended_action,
    recommendation_priority;
