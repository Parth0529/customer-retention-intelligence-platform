-- Customer Retention Intelligence Platform — Versioned ML Predictions Table
-- Additive DDL: preserves all existing Phase 3 tables and analytical views.
-- Clearly separates out-of-fold training predictions ('train_oof'),
-- held-out test predictions ('test_holdout'), and any in-sample scores ('in_sample').

CREATE TABLE IF NOT EXISTS churn_predictions (
    customer_id           TEXT           NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    model_version         TEXT           NOT NULL,
    model_name            TEXT           NOT NULL,
    evaluation_split      TEXT           NOT NULL CHECK (
        evaluation_split IN ('train_oof', 'test_holdout', 'in_sample')
    ),
    predicted_probability NUMERIC(8, 6)  NOT NULL CHECK (
        predicted_probability >= 0.0 AND predicted_probability <= 1.0
    ),
    threshold_used        NUMERIC(5, 4)  NOT NULL CHECK (
        threshold_used >= 0.0 AND threshold_used <= 1.0
    ),
    predicted_churn       SMALLINT       NOT NULL CHECK (predicted_churn IN (0, 1)),
    scored_at             TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    PRIMARY KEY (customer_id, model_version, evaluation_split)
);

CREATE INDEX IF NOT EXISTS idx_predictions_model_split
    ON churn_predictions (model_version, evaluation_split);

CREATE INDEX IF NOT EXISTS idx_predictions_predicted_churn
    ON churn_predictions (predicted_churn);

CREATE INDEX IF NOT EXISTS idx_predictions_probability
    ON churn_predictions (predicted_probability DESC);
