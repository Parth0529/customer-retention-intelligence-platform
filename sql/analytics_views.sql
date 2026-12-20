-- Customer Retention Intelligence Platform — Analytical SQL Views
-- Uses JOINs, CTEs, CASE expressions, conditional aggregation, window functions,
-- ranking, subqueries, and GROUP BY / HAVING.
-- IMPORTANT: Historical snapshot monthly charges are NOT validated future revenue loss forecasts.

-- 1. Denormalized analytical base view joining all normalized tables
CREATE OR REPLACE VIEW vw_customer_analytics_base AS
SELECT
    c.customer_id,
    c.gender,
    c.is_senior_citizen,
    c.has_partner,
    c.has_dependents,
    c.tenure_months,
    CASE
        WHEN c.tenure_months <= 12 THEN '0-12 months'
        WHEN c.tenure_months <= 24 THEN '13-24 months'
        WHEN c.tenure_months <= 48 THEN '25-48 months'
        WHEN c.tenure_months <= 60 THEN '49-60 months'
        ELSE '61-72 months'
    END AS tenure_segment,
    CASE
        WHEN c.tenure_months <= 12 THEN 1
        WHEN c.tenure_months <= 24 THEN 2
        WHEN c.tenure_months <= 48 THEN 3
        WHEN c.tenure_months <= 60 THEN 4
        ELSE 5
    END AS tenure_sort_order,
    s.phone_service,
    s.multiple_lines,
    s.internet_service,
    s.online_security,
    s.online_backup,
    s.device_protection,
    s.tech_support,
    s.streaming_tv,
    s.streaming_movies,
    (
        (CASE WHEN s.online_security = 'Yes' THEN 1 ELSE 0 END)
        + (CASE WHEN s.online_backup = 'Yes' THEN 1 ELSE 0 END)
        + (CASE WHEN s.device_protection = 'Yes' THEN 1 ELSE 0 END)
        + (CASE WHEN s.tech_support = 'Yes' THEN 1 ELSE 0 END)
        + (CASE WHEN s.streaming_tv = 'Yes' THEN 1 ELSE 0 END)
        + (CASE WHEN s.streaming_movies = 'Yes' THEN 1 ELSE 0 END)
    ) AS internet_addon_count,
    b.contract_type,
    b.paperless_billing,
    b.payment_method,
    b.monthly_charges,
    b.total_charges,
    b.total_charges_was_blank,
    b.churn_label,
    b.churned,
    b.churn_flag
FROM customers c
INNER JOIN customer_services s ON s.customer_id = c.customer_id
INNER JOIN customer_billing b ON b.customer_id = c.customer_id;

-- 2. Executive KPI snapshot summary (conditional aggregation)
CREATE OR REPLACE VIEW vw_kpi_summary AS
SELECT
    COUNT(*)::INTEGER AS total_customers,
    COUNT(*) FILTER (WHERE NOT churned)::INTEGER AS retained_customers,
    COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
    ROUND((COUNT(*) FILTER (WHERE churned)::NUMERIC / NULLIF(COUNT(*), 0)) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(AVG(monthly_charges) FILTER (WHERE churned), 2) AS avg_monthly_charges_churned,
    ROUND(AVG(monthly_charges) FILTER (WHERE NOT churned), 2) AS avg_monthly_charges_retained,
    ROUND(SUM(monthly_charges), 2) AS total_monthly_charges_snapshot,
    ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot,
    ROUND(
        (SUM(monthly_charges) FILTER (WHERE churned) / NULLIF(SUM(monthly_charges), 0)) * 100,
        2
    ) AS churned_monthly_charge_share_pct,
    ROUND(AVG(tenure_months), 2) AS avg_tenure_months,
    ROUND(AVG(total_charges), 2) AS avg_total_charges
FROM vw_customer_analytics_base;

-- 3. Contract-level churn summary with ranking & share window functions
CREATE OR REPLACE VIEW vw_churn_by_contract AS
WITH contract_stats AS (
    SELECT
        contract_type,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE NOT churned)::INTEGER AS retained_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot,
        ROUND(AVG(tenure_months), 2) AS avg_tenure_months
    FROM vw_customer_analytics_base
    GROUP BY contract_type
)
SELECT
    contract_type,
    total_customers,
    retained_customers,
    churned_customers,
    ROUND((churned_customers::NUMERIC / NULLIF(total_customers, 0)) * 100, 2) AS churn_rate_pct,
    ROUND((total_customers::NUMERIC / SUM(total_customers) OVER ()) * 100, 2) AS customer_share_pct,
    ROUND(
        (churned_customers::NUMERIC / NULLIF(SUM(churned_customers) OVER (), 0)) * 100,
        2
    ) AS churn_count_share_pct,
    avg_monthly_charges,
    churned_monthly_charges_snapshot,
    avg_tenure_months,
    RANK() OVER (
        ORDER BY (churned_customers::NUMERIC / NULLIF(total_customers, 0)) DESC
    ) AS churn_rate_rank
FROM contract_stats
ORDER BY churn_rate_rank;

-- 4. Tenure-based segmentation with cumulative churn share
CREATE OR REPLACE VIEW vw_churn_by_tenure_segment AS
WITH tenure_stats AS (
    SELECT
        tenure_segment,
        tenure_sort_order,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE NOT churned)::INTEGER AS retained_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
    FROM vw_customer_analytics_base
    GROUP BY tenure_segment, tenure_sort_order
)
SELECT
    tenure_segment,
    total_customers,
    retained_customers,
    churned_customers,
    ROUND((churned_customers::NUMERIC / NULLIF(total_customers, 0)) * 100, 2) AS churn_rate_pct,
    avg_monthly_charges,
    churned_monthly_charges_snapshot,
    ROUND(
        (
            SUM(churned_customers) OVER (ORDER BY tenure_sort_order)
            / NULLIF(SUM(churned_customers) OVER (), 0)::NUMERIC
        ) * 100,
        2
    ) AS cumulative_churn_share_pct
FROM tenure_stats
ORDER BY tenure_sort_order;

-- 5. High-value customer segmentation (above-median/quartile monthly charges via subquery + NTILE)
CREATE OR REPLACE VIEW vw_high_value_segments AS
WITH charge_tiers AS (
    SELECT
        customer_id,
        contract_type,
        tenure_segment,
        internet_service,
        monthly_charges,
        total_charges,
        churned,
        CASE
            WHEN monthly_charges >= (
                SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY monthly_charges)
                FROM customer_billing
            ) THEN 'High Value (Top 25%)'
            WHEN monthly_charges >= (
                SELECT PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY monthly_charges)
                FROM customer_billing
            ) THEN 'Upper-Mid Value (50-75%)'
            WHEN monthly_charges >= (
                SELECT PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY monthly_charges)
                FROM customer_billing
            ) THEN 'Lower-Mid Value (25-50%)'
            ELSE 'Entry Value (Bottom 25%)'
        END AS value_tier,
        NTILE(4) OVER (ORDER BY monthly_charges DESC) AS monthly_charge_quartile
    FROM vw_customer_analytics_base
)
SELECT
    value_tier,
    COUNT(*)::INTEGER AS total_customers,
    COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
    ROUND((COUNT(*) FILTER (WHERE churned)::NUMERIC / NULLIF(COUNT(*), 0)) * 100, 2) AS churn_rate_pct,
    ROUND(MIN(monthly_charges), 2) AS min_monthly_charges,
    ROUND(MAX(monthly_charges), 2) AS max_monthly_charges,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
FROM charge_tiers
GROUP BY value_tier
HAVING COUNT(*) >= 100
ORDER BY avg_monthly_charges DESC;

-- 6. Service-level churn analysis across internet service, security, and support
CREATE OR REPLACE VIEW vw_service_level_churn AS
WITH service_breakdown AS (
    SELECT
        'internet_service' AS service_dimension,
        internet_service AS service_value,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
    FROM vw_customer_analytics_base
    GROUP BY internet_service

    UNION ALL

    SELECT
        'online_security' AS service_dimension,
        online_security AS service_value,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
    FROM vw_customer_analytics_base
    GROUP BY online_security

    UNION ALL

    SELECT
        'tech_support' AS service_dimension,
        tech_support AS service_value,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
    FROM vw_customer_analytics_base
    GROUP BY tech_support

    UNION ALL

    SELECT
        'payment_method' AS service_dimension,
        payment_method AS service_value,
        COUNT(*)::INTEGER AS total_customers,
        COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
        ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot
    FROM vw_customer_analytics_base
    GROUP BY payment_method
)
SELECT
    service_dimension,
    service_value,
    total_customers,
    churned_customers,
    ROUND((churned_customers::NUMERIC / NULLIF(total_customers, 0)) * 100, 2) AS churn_rate_pct,
    avg_monthly_charges,
    churned_monthly_charges_snapshot,
    DENSE_RANK() OVER (
        PARTITION BY service_dimension
        ORDER BY (churned_customers::NUMERIC / NULLIF(total_customers, 0)) DESC
    ) AS dimension_risk_rank
FROM service_breakdown
ORDER BY service_dimension, dimension_risk_rank;

-- 7. High-risk cross-segment cohort view (HAVING filter for meaningful sample sizes)
CREATE OR REPLACE VIEW vw_high_risk_cohorts AS
SELECT
    contract_type,
    internet_service,
    payment_method,
    COUNT(*)::INTEGER AS total_customers,
    COUNT(*) FILTER (WHERE churned)::INTEGER AS churned_customers,
    ROUND((COUNT(*) FILTER (WHERE churned)::NUMERIC / NULLIF(COUNT(*), 0)) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(monthly_charges) FILTER (WHERE churned), 2) AS churned_monthly_charges_snapshot,
    ROUND(
        AVG((COUNT(*) FILTER (WHERE churned)::NUMERIC / NULLIF(COUNT(*), 0)) * 100) OVER (),
        2
    ) AS avg_cohort_churn_rate_pct
FROM vw_customer_analytics_base
GROUP BY contract_type, internet_service, payment_method
HAVING COUNT(*) >= 100
ORDER BY churn_rate_pct DESC, total_customers DESC;
