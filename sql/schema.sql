-- Customer Retention Intelligence Platform — Normalized PostgreSQL Schema
-- Idempotent DDL: uses CREATE TABLE/INDEX IF NOT EXISTS and never drops existing objects.
-- Source dataset: IBM Telco Customer Churn (retrospective cross-sectional snapshot).

CREATE TABLE IF NOT EXISTS customers (
    customer_id        TEXT        PRIMARY KEY,
    gender             TEXT        NOT NULL CHECK (gender IN ('Female', 'Male')),
    is_senior_citizen  BOOLEAN     NOT NULL,
    has_partner        BOOLEAN     NOT NULL,
    has_dependents     BOOLEAN     NOT NULL,
    tenure_months      INTEGER     NOT NULL CHECK (tenure_months >= 0 AND tenure_months <= 120),
    loaded_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_customer_id_format CHECK (customer_id ~ '^[0-9]{4}-[A-Z]{5}$')
);

CREATE TABLE IF NOT EXISTS customer_services (
    customer_id        TEXT        PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service      TEXT        NOT NULL CHECK (phone_service IN ('Yes', 'No')),
    multiple_lines     TEXT        NOT NULL CHECK (multiple_lines IN ('Yes', 'No', 'No phone service')),
    internet_service   TEXT        NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    online_security    TEXT        NOT NULL CHECK (online_security IN ('Yes', 'No', 'No internet service')),
    online_backup      TEXT        NOT NULL CHECK (online_backup IN ('Yes', 'No', 'No internet service')),
    device_protection  TEXT        NOT NULL CHECK (device_protection IN ('Yes', 'No', 'No internet service')),
    tech_support       TEXT        NOT NULL CHECK (tech_support IN ('Yes', 'No', 'No internet service')),
    streaming_tv       TEXT        NOT NULL CHECK (streaming_tv IN ('Yes', 'No', 'No internet service')),
    streaming_movies   TEXT        NOT NULL CHECK (streaming_movies IN ('Yes', 'No', 'No internet service')),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_phone_multiple_lines CHECK (
        (phone_service = 'No' AND multiple_lines = 'No phone service')
        OR (phone_service = 'Yes' AND multiple_lines IN ('Yes', 'No'))
    ),
    CONSTRAINT chk_internet_addons_consistency CHECK (
        (
            internet_service = 'No'
            AND online_security = 'No internet service'
            AND online_backup = 'No internet service'
            AND device_protection = 'No internet service'
            AND tech_support = 'No internet service'
            AND streaming_tv = 'No internet service'
            AND streaming_movies = 'No internet service'
        )
        OR (
            internet_service IN ('DSL', 'Fiber optic')
            AND online_security IN ('Yes', 'No')
            AND online_backup IN ('Yes', 'No')
            AND device_protection IN ('Yes', 'No')
            AND tech_support IN ('Yes', 'No')
            AND streaming_tv IN ('Yes', 'No')
            AND streaming_movies IN ('Yes', 'No')
        )
    )
);

CREATE TABLE IF NOT EXISTS customer_billing (
    customer_id             TEXT           PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    contract_type           TEXT           NOT NULL CHECK (contract_type IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing       BOOLEAN        NOT NULL,
    payment_method          TEXT           NOT NULL CHECK (
        payment_method IN (
            'Bank transfer (automatic)',
            'Credit card (automatic)',
            'Electronic check',
            'Mailed check'
        )
    ),
    monthly_charges         NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges           NUMERIC(12, 2) NOT NULL CHECK (total_charges >= 0),
    total_charges_was_blank BOOLEAN        NOT NULL DEFAULT FALSE,
    churn_label             TEXT           NOT NULL CHECK (churn_label IN ('Yes', 'No')),
    churned                 BOOLEAN        NOT NULL,
    churn_flag              SMALLINT       NOT NULL CHECK (churn_flag IN (0, 1)),
    updated_at              TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_churn_consistency CHECK (
        (churned = TRUE AND churn_label = 'Yes' AND churn_flag = 1)
        OR (churned = FALSE AND churn_label = 'No' AND churn_flag = 0)
    ),
    CONSTRAINT chk_blank_total_charges_nonnegative CHECK (
        (NOT total_charges_was_blank) OR (total_charges = 0.00)
    )
);

CREATE INDEX IF NOT EXISTS idx_customers_tenure ON customers (tenure_months);
CREATE INDEX IF NOT EXISTS idx_services_internet ON customer_services (internet_service);
CREATE INDEX IF NOT EXISTS idx_services_tech_support ON customer_services (tech_support);
CREATE INDEX IF NOT EXISTS idx_services_online_security ON customer_services (online_security);
CREATE INDEX IF NOT EXISTS idx_billing_contract ON customer_billing (contract_type);
CREATE INDEX IF NOT EXISTS idx_billing_payment_method ON customer_billing (payment_method);
CREATE INDEX IF NOT EXISTS idx_billing_churned ON customer_billing (churned);
CREATE INDEX IF NOT EXISTS idx_billing_monthly_charges ON customer_billing (monthly_charges);
