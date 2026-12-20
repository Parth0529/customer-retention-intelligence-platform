-- Customer Retention Intelligence Platform — PostgreSQL Data Quality Checks
-- Each query returns issue_count = 0 (or exact reconciled metrics) when healthy.

-- 1. Row count reconciliation across normalized tables
SELECT
    (SELECT COUNT(*) FROM customers) AS customers_count,
    (SELECT COUNT(*) FROM customer_services) AS customer_services_count,
    (SELECT COUNT(*) FROM customer_billing) AS customer_billing_count,
    (SELECT COUNT(*) FROM vw_customer_analytics_base) AS joined_view_count;

-- 2. Orphan checks (should all return 0)
SELECT
    (
        SELECT COUNT(*)
        FROM customer_services s
        WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = s.customer_id)
    ) AS orphan_services,
    (
        SELECT COUNT(*)
        FROM customer_billing b
        WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = b.customer_id)
    ) AS orphan_billing,
    (
        SELECT COUNT(*)
        FROM customers c
        WHERE NOT EXISTS (SELECT 1 FROM customer_services s WHERE s.customer_id = c.customer_id)
    ) AS customers_missing_services,
    (
        SELECT COUNT(*)
        FROM customers c
        WHERE NOT EXISTS (SELECT 1 FROM customer_billing b WHERE b.customer_id = c.customer_id)
    ) AS customers_missing_billing;

-- 3. Duplicate customer IDs check (should return 0 rows)
SELECT customer_id, COUNT(*) AS occurrence_count
FROM customers
GROUP BY customer_id
HAVING COUNT(*) > 1;

-- 4. Blank TotalCharges imputation audit (expects 11 rows, all tenure_months = 0, churned = FALSE)
SELECT
    COUNT(*)::INTEGER AS imputed_blank_count,
    MIN(c.tenure_months) AS min_tenure_months,
    MAX(c.tenure_months) AS max_tenure_months,
    COUNT(*) FILTER (WHERE b.total_charges <> 0.00)::INTEGER AS nonzero_imputed_charges,
    COUNT(*) FILTER (WHERE b.churned)::INTEGER AS churned_imputed_rows
FROM customers c
INNER JOIN customer_billing b ON b.customer_id = c.customer_id
WHERE b.total_charges_was_blank = TRUE;

-- 5. Numeric range & null sanity check (should all return 0)
SELECT
    COUNT(*) FILTER (WHERE c.tenure_months < 0 OR c.tenure_months > 120)::INTEGER AS bad_tenure,
    COUNT(*) FILTER (WHERE b.monthly_charges < 0)::INTEGER AS negative_monthly_charges,
    COUNT(*) FILTER (WHERE b.total_charges < 0)::INTEGER AS negative_total_charges
FROM customers c
INNER JOIN customer_billing b ON b.customer_id = c.customer_id;

-- 6. Customers paying above overall average monthly charge (subquery check)
SELECT COUNT(*)::INTEGER AS above_avg_monthly_charge_customers
FROM customer_billing
WHERE monthly_charges > (SELECT AVG(monthly_charges) FROM customer_billing);
