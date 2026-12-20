"""Phase 5 retention intelligence: risk tiers, prioritization, rules, and campaign simulation.

Design principles:
- Classification threshold (frozen ``0.34``) is kept strictly separate from risk tiers.
- Rule-based recommendations use ONLY actionable service, contract, and billing attributes
  plus model risk/driver signals. Protected/demographic attributes are explicitly stripped
  before rule evaluation and never influence offers or intervention priority.
- All financial exposure metrics and campaign simulations are labeled as illustrative
  hypothetical scenarios, not validated forecasts or causal ROI guarantees.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

# Explicitly excluded from recommendation assignment and intervention priority.
PROTECTED_OR_DEMOGRAPHIC_COLUMNS: frozenset[str] = frozenset(
    {
        "gender",
        "is_senior_citizen",
        "has_partner",
        "has_dependents",
    }
)

RISK_TIER_ORDER: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

PRIORITY_ORDER_MAP: dict[str, int] = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Critical": 4,
}


@dataclass(frozen=True)
class RiskTierConfig:
    """Configurable probability boundaries for customer risk segmentation.

    Default boundaries are intentionally decoupled from the frozen ``0.34`` binary
    classification threshold (which was chosen for F1/cost balance on OOF predictions):
    - ``Low``:      [0.00, 0.20)  — below baseline churn rate (~26.5%).
    - ``Medium``:   [0.20, 0.40)  — spans baseline rate and the 0.34 operating threshold.
    - ``High``:     [0.40, 0.65)  — elevated risk warranting proactive outreach.
    - ``Critical``: [0.65, 1.00]  — highest risk warranting urgent retention review.
    """

    medium_min: float = 0.20
    high_min: float = 0.40
    critical_min: float = 0.65

    def __post_init__(self) -> None:
        if not (0.0 < self.medium_min < self.high_min < self.critical_min < 1.0):
            raise ValueError(
                "Risk tier boundaries must satisfy 0 < medium_min < high_min < critical_min < 1.0, "
                f"got ({self.medium_min}, {self.high_min}, {self.critical_min})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "tier_ranges": {
                "Low": f"[0.00, {self.medium_min:.2f})",
                "Medium": f"[{self.medium_min:.2f}, {self.high_min:.2f})",
                "High": f"[{self.high_min:.2f}, {self.critical_min:.2f})",
                "Critical": f"[{self.critical_min:.2f}, 1.00]",
            },
            "note": (
                "Risk tiers are independent of the frozen 0.34 binary classification threshold "
                "used to set predicted_churn."
            ),
        }


@dataclass(frozen=True)
class PrioritizationConfig:
    """Transparent scoring assumptions for illustrative revenue exposure & ranking."""

    illustrative_horizon_months: float = 6.0
    probability_weight: float = 0.55
    exposure_weight: float = 0.45

    def __post_init__(self) -> None:
        if self.illustrative_horizon_months <= 0:
            raise ValueError("illustrative_horizon_months must be > 0.")
        if self.probability_weight < 0 or self.exposure_weight < 0:
            raise ValueError("Prioritization weights must be non-negative.")
        if not np.isclose(self.probability_weight + self.exposure_weight, 1.0):
            raise ValueError("probability_weight + exposure_weight must equal 1.0.")


@dataclass(frozen=True)
class RetentionRecommendation:
    """Structured output for a single rule-based retention action."""

    action_code: str
    recommended_action: str
    rationale: str
    priority: str
    estimated_intervention_cost_usd: float
    action_driver: str
    causal_claim: bool = False


@dataclass(frozen=True)
class CampaignConfig:
    """Parameters for a hypothetical retention outreach campaign simulation."""

    name: str
    contact_budget_usd: float
    intervention_cost_usd: float | None = 40.0
    use_recommended_cost: bool = False
    assumed_save_rate: float = 0.25
    retention_months: float = 6.0
    max_contacts: int | None = None
    target_tiers: tuple[str, ...] | None = None
    rank_by: str = "illustrative_revenue_exposure"

    def __post_init__(self) -> None:
        if self.contact_budget_usd < 0:
            raise ValueError("contact_budget_usd must be >= 0.")
        if not self.use_recommended_cost:
            if self.intervention_cost_usd is None or self.intervention_cost_usd < 0:
                raise ValueError(
                    "intervention_cost_usd must be >= 0 when use_recommended_cost is False."
                )
        if not (0.0 <= self.assumed_save_rate <= 1.0):
            raise ValueError("assumed_save_rate must be between 0.0 and 1.0.")
        if self.retention_months < 0:
            raise ValueError("retention_months must be >= 0.")
        if self.max_contacts is not None and self.max_contacts < 0:
            raise ValueError("max_contacts must be >= 0 when provided.")
        if self.target_tiers is not None:
            invalid = set(self.target_tiers) - set(RISK_TIER_ORDER)
            if invalid:
                raise ValueError(f"Invalid target_tiers: {sorted(invalid)}")
        if self.rank_by not in {
            "illustrative_revenue_exposure",
            "priority_score",
            "predicted_probability",
            "monthly_revenue_at_risk",
        }:
            raise ValueError(f"Unsupported rank_by column: {self.rank_by!r}")


def assign_risk_tier(
    probabilities: pd.Series | np.ndarray | Iterable[float],
    config: RiskTierConfig | None = None,
) -> pd.Series:
    """Map calibrated churn probabilities in [0, 1] to Low/Medium/High/Critical tiers."""
    cfg = config or RiskTierConfig()
    probs = np.asarray(list(probabilities), dtype="float64")
    if len(probs) == 0:
        return pd.Series([], dtype="object", name="risk_tier")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("All churn probabilities must be finite and within [0.0, 1.0].")

    tiers = np.where(
        probs >= cfg.critical_min,
        "Critical",
        np.where(
            probs >= cfg.high_min,
            "High",
            np.where(probs >= cfg.medium_min, "Medium", "Low"),
        ),
    )
    return pd.Series(tiers, dtype="object", name="risk_tier")


def _extract_actionable_driver_features(top_risk_drivers: Any) -> list[str]:
    if not isinstance(top_risk_drivers, list):
        return []
    features: list[str] = []
    for item in top_risk_drivers:
        if isinstance(item, Mapping):
            feat = str(item.get("feature", ""))
            if feat and feat not in PROTECTED_OR_DEMOGRAPHIC_COLUMNS:
                features.append(feat)
    return features


def _sanitize_row_for_rules(row: Mapping[str, Any]) -> dict[str, Any]:
    """Strip protected/demographic fields so rule evaluation cannot depend on them."""
    return {k: v for k, v in row.items() if k not in PROTECTED_OR_DEMOGRAPHIC_COLUMNS}


def recommend_retention_action(
    row: Mapping[str, Any],
    risk_tier: str,
    top_risk_drivers: list[dict[str, Any]] | None = None,
) -> RetentionRecommendation:
    """Assign a transparent, rule-based retention action using actionable attributes only.

    Protected/demographic attributes (``gender``, ``is_senior_citizen``, ``has_partner``,
    ``has_dependents``) are removed before any condition is evaluated.
    No causal retention effect is claimed for any recommendation.
    """
    if risk_tier not in PRIORITY_ORDER_MAP:
        raise ValueError(f"Unknown risk_tier: {risk_tier!r}")

    safe = _sanitize_row_for_rules(row)
    contract = str(safe.get("contract_type", ""))
    payment = str(safe.get("payment_method", ""))
    internet = str(safe.get("internet_service", ""))
    online_sec = str(safe.get("online_security", ""))
    tech_supp = str(safe.get("tech_support", ""))
    online_bkp = str(safe.get("online_backup", ""))
    device_prot = str(safe.get("device_protection", ""))
    tenure = float(safe.get("tenure_months", 0.0))
    monthly = float(safe.get("monthly_charges", 0.0))

    drivers = _extract_actionable_driver_features(top_risk_drivers)
    driver_note = f" (model risk driver: {drivers[0]})" if drivers else ""

    if risk_tier == "Low":
        return RetentionRecommendation(
            action_code="MONITOR_ONLY",
            recommended_action="Maintain standard service; no proactive incentive",
            rationale=(
                "Customer falls in the Low risk tier. Avoid unnecessary outreach cost "
                "and preserve budget for higher-risk segments."
            ),
            priority="Low",
            estimated_intervention_cost_usd=0.0,
            action_driver="low_risk_tier",
        )

    if contract == "Month-to-month" and tenure <= 12 and risk_tier in {"High", "Critical"}:
        return RetentionRecommendation(
            action_code="ONBOARDING_CONTRACT_MIGRATION",
            recommended_action="Early-tenure check-in + 12-month contract migration offer",
            rationale=(
                f"Month-to-month contract combined with short tenure ({int(tenure)} mo) "
                f"in {risk_tier} risk tier{driver_note}."
            ),
            priority="Critical" if risk_tier == "Critical" else "High",
            estimated_intervention_cost_usd=45.0,
            action_driver="contract_type_and_tenure",
        )

    if internet == "Fiber optic" and (online_sec == "No" or tech_supp == "No"):
        missing_addons = [
            name
            for name, val in (("Online Security", online_sec), ("Tech Support", tech_supp))
            if val == "No"
        ]
        addon_text = " & ".join(missing_addons)
        return RetentionRecommendation(
            action_code="FIBER_SUPPORT_BUNDLE",
            recommended_action=f"Offer discounted {addon_text} bundle + service quality review",
            rationale=(
                f"Fiber optic customer lacks {addon_text} in {risk_tier} risk tier{driver_note}."
            ),
            priority="Critical" if risk_tier == "Critical" else "High",
            estimated_intervention_cost_usd=35.0,
            action_driver="fiber_missing_support_or_security",
        )

    if payment == "Electronic check" and risk_tier in {"Medium", "High", "Critical"}:
        return RetentionRecommendation(
            action_code="AUTOPAY_INCENTIVE",
            recommended_action="Encourage switch to automatic bank transfer or credit card",
            rationale=(
                f"Electronic check payment method associated with elevated churn in snapshot data "
                f"for {risk_tier} risk tier{driver_note}."
            ),
            priority="High" if risk_tier == "Critical" else "Medium",
            estimated_intervention_cost_usd=20.0,
            action_driver="payment_method",
        )

    if contract == "Month-to-month" and monthly >= 70.0:
        return RetentionRecommendation(
            action_code="VALUE_PLAN_REVIEW",
            recommended_action="Account value review + loyalty discount for annual plan",
            rationale=(
                f"High monthly billing (${monthly:.2f}/mo) on a month-to-month contract "
                f"in {risk_tier} risk tier{driver_note}."
            ),
            priority="Critical" if risk_tier == "Critical" else "High",
            estimated_intervention_cost_usd=40.0,
            action_driver="monthly_charges_and_contract",
        )

    if internet in {"DSL", "Fiber optic"} and online_bkp == "No" and device_prot == "No":
        return RetentionRecommendation(
            action_code="PROTECTION_TRIAL",
            recommended_action="Offer 3-month trial of backup/device protection add-ons",
            rationale=(
                f"Internet subscriber without backup or device protection in {risk_tier} "
                f"risk tier{driver_note}."
            ),
            priority="Medium" if risk_tier == "Medium" else "High",
            estimated_intervention_cost_usd=25.0,
            action_driver="service_addon_engagement",
        )

    return RetentionRecommendation(
        action_code="PROACTIVE_CHECK_IN",
        recommended_action="Proactive customer success outreach and satisfaction survey",
        rationale=(
            f"Customer is in the {risk_tier} risk tier without a more specific contract or "
            f"service trigger{driver_note}."
        ),
        priority="High" if risk_tier in {"High", "Critical"} else "Medium",
        estimated_intervention_cost_usd=15.0 if risk_tier == "Medium" else 30.0,
        action_driver="general_risk_tier",
    )


def build_customer_intelligence_table(
    customers_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    driver_summaries_df: pd.DataFrame | None = None,
    risk_config: RiskTierConfig | None = None,
    priority_config: PrioritizationConfig | None = None,
) -> pd.DataFrame:
    """Combine customer attributes, calibrated predictions, risk tiers, rules & priority.

    Preserves ``evaluation_split`` (``train_oof`` vs ``test_holdout`` vs ``in_sample``)
    so downstream consumers never mix validation splits.
    """
    r_cfg = risk_config or RiskTierConfig()
    p_cfg = priority_config or PrioritizationConfig()

    required_pred_cols = {
        "customer_id",
        "predicted_probability",
        "threshold_used",
        "predicted_churn",
    }
    missing_pred = sorted(required_pred_cols - set(predictions_df.columns))
    if missing_pred:
        raise ValueError(f"predictions_df missing required columns: {missing_pred}")
    if "customer_id" not in customers_df.columns or "monthly_charges" not in customers_df.columns:
        raise ValueError("customers_df must include 'customer_id' and 'monthly_charges'.")

    merged = predictions_df.merge(
        customers_df, on="customer_id", how="inner", suffixes=("", "_cust")
    )
    if driver_summaries_df is not None:
        driver_cols = [
            c
            for c in (
                "customer_id",
                "raw_margin_logit",
                "raw_uncalibrated_probability",
                "top_risk_drivers",
                "top_protective_drivers",
            )
            if c in driver_summaries_df.columns
        ]
        merged = merged.merge(driver_summaries_df[driver_cols], on="customer_id", how="left")
    else:
        merged["raw_margin_logit"] = np.nan
        merged["raw_uncalibrated_probability"] = np.nan
        merged["top_risk_drivers"] = [[] for _ in range(len(merged))]
        merged["top_protective_drivers"] = [[] for _ in range(len(merged))]

    probs = merged["predicted_probability"].astype("float64")
    monthly = merged["monthly_charges"].astype("float64")

    merged["risk_tier"] = assign_risk_tier(probs, config=r_cfg).values
    merged["monthly_revenue_at_risk"] = np.round(probs * monthly, 2)
    merged["illustrative_revenue_exposure"] = np.round(
        probs * monthly * p_cfg.illustrative_horizon_months, 2
    )

    max_exposure = float(merged["illustrative_revenue_exposure"].max()) if len(merged) else 0.0
    norm_exposure = (
        merged["illustrative_revenue_exposure"] / max_exposure if max_exposure > 0 else 0.0
    )
    merged["priority_score"] = np.round(
        100.0 * (p_cfg.probability_weight * probs + p_cfg.exposure_weight * norm_exposure),
        2,
    )

    # Rank strictly within each evaluation_split when present so splits never compete.
    if "evaluation_split" in merged.columns:
        merged["priority_rank"] = (
            merged.groupby("evaluation_split")["priority_score"]
            .rank(method="first", ascending=False)
            .astype("int64")
        )
    else:
        merged["priority_rank"] = (
            merged["priority_score"].rank(method="first", ascending=False).astype("int64")
        )

    recs: list[RetentionRecommendation] = []
    for row in merged.to_dict(orient="records"):
        drivers = row.get("top_risk_drivers")
        recs.append(
            recommend_retention_action(
                row=row,
                risk_tier=str(row["risk_tier"]),
                top_risk_drivers=drivers if isinstance(drivers, list) else None,
            )
        )

    merged["action_code"] = [r.action_code for r in recs]
    merged["recommended_action"] = [r.recommended_action for r in recs]
    merged["recommendation_rationale"] = [r.rationale for r in recs]
    merged["recommendation_priority"] = [r.priority for r in recs]
    merged["estimated_intervention_cost_usd"] = [r.estimated_intervention_cost_usd for r in recs]
    merged["action_driver"] = [r.action_driver for r in recs]
    merged["exposure_horizon_months"] = p_cfg.illustrative_horizon_months

    return merged


def simulate_campaign(
    prioritized_df: pd.DataFrame,
    config: CampaignConfig,
) -> dict[str, Any]:
    """Simulate a hypothetical retention campaign under budget and save-rate assumptions.

    Expected saved customers use the probabilistic expected value ``sum(p_i * save_rate)``.
    All outputs are explicitly labeled as hypothetical scenarios, not validated forecasts.
    """
    required_cols = {"predicted_probability", "monthly_charges"}
    missing = sorted(required_cols - set(prioritized_df.columns))
    if missing:
        raise ValueError(f"prioritized_df missing required columns: {missing}")

    if config.use_recommended_cost and "estimated_intervention_cost_usd" not in prioritized_df:
        raise ValueError(
            "estimated_intervention_cost_usd column required when use_recommended_cost=True."
        )

    candidates = prioritized_df.copy()
    if config.target_tiers is not None:
        if "risk_tier" not in candidates.columns:
            raise ValueError("risk_tier column required when target_tiers is specified.")
        candidates = candidates[candidates["risk_tier"].isin(config.target_tiers)]

    if len(candidates) == 0 or config.contact_budget_usd == 0.0 or config.max_contacts == 0:
        return {
            "scenario_name": config.name,
            "contact_budget_usd": round(config.contact_budget_usd, 2),
            "intervention_cost_mode": (
                "recommended_per_customer" if config.use_recommended_cost else "flat_per_customer"
            ),
            "assumed_save_rate": config.assumed_save_rate,
            "retention_months": config.retention_months,
            "target_tiers": (
                list(config.target_tiers) if config.target_tiers else list(RISK_TIER_ORDER)
            ),
            "rank_by": config.rank_by,
            "eligible_customers": int(len(candidates)),
            "targeted_customers": 0,
            "total_campaign_cost_usd": 0.0,
            "budget_utilization_pct": 0.0,
            "expected_saved_customers": 0.0,
            "gross_retained_revenue_usd": 0.0,
            "net_benefit_usd": 0.0,
            "roi_pct": None,
            "break_even_save_rate": None,
            "break_even_retention_months": None,
            "scenario_label": "HYPOTHETICAL_SCENARIO_NOT_VALIDATED_FORECAST",
        }

    sort_col = config.rank_by if config.rank_by in candidates.columns else "predicted_probability"
    candidates = candidates.sort_values(sort_col, ascending=False).reset_index(drop=True)

    probs = candidates["predicted_probability"].astype("float64").to_numpy()
    monthly = candidates["monthly_charges"].astype("float64").to_numpy()
    if config.use_recommended_cost:
        costs = np.maximum(
            candidates["estimated_intervention_cost_usd"].astype("float64").to_numpy(), 0.0
        )
    else:
        assert config.intervention_cost_usd is not None
        costs = np.full(len(candidates), float(config.intervention_cost_usd), dtype="float64")

    # Exclude zero-cost monitor-only rows when running variable-cost outreach campaigns.
    selected_idx: list[int] = []
    spent = 0.0
    max_n = config.max_contacts if config.max_contacts is not None else len(candidates)

    for i in range(len(candidates)):
        if len(selected_idx) >= max_n:
            break
        cost_i = float(costs[i])
        if config.use_recommended_cost and cost_i <= 0.0:
            continue
        if spent + cost_i <= config.contact_budget_usd + 1e-9:
            selected_idx.append(i)
            spent += cost_i

    if not selected_idx:
        total_cost = 0.0
        expected_saved = 0.0
        gross_retained = 0.0
        net_benefit = 0.0
        roi_pct = None
        be_save_rate = None
        be_months = None
    else:
        idx_arr = np.asarray(selected_idx, dtype="int64")
        p_sel = probs[idx_arr]
        m_sel = monthly[idx_arr]

        total_cost = float(spent)
        expected_saved = float(np.sum(p_sel * config.assumed_save_rate))
        gross_retained = float(
            np.sum(p_sel * config.assumed_save_rate * m_sel * config.retention_months)
        )
        net_benefit = gross_retained - total_cost
        roi_pct = (net_benefit / total_cost * 100.0) if total_cost > 0 else None

        denom_save = float(np.sum(p_sel * m_sel * config.retention_months))
        be_save_rate = (total_cost / denom_save) if denom_save > 0 else None

        denom_months = float(np.sum(p_sel * config.assumed_save_rate * m_sel))
        be_months = (total_cost / denom_months) if denom_months > 0 else None

    utilization = (
        (total_cost / config.contact_budget_usd * 100.0) if config.contact_budget_usd > 0 else 0.0
    )

    return {
        "scenario_name": config.name,
        "contact_budget_usd": round(config.contact_budget_usd, 2),
        "intervention_cost_mode": (
            "recommended_per_customer" if config.use_recommended_cost else "flat_per_customer"
        ),
        "assumed_save_rate": config.assumed_save_rate,
        "retention_months": config.retention_months,
        "target_tiers": list(config.target_tiers) if config.target_tiers else list(RISK_TIER_ORDER),
        "rank_by": sort_col,
        "eligible_customers": int(len(candidates)),
        "targeted_customers": int(len(selected_idx)),
        "total_campaign_cost_usd": round(total_cost, 2),
        "budget_utilization_pct": round(utilization, 2),
        "expected_saved_customers": round(expected_saved, 2),
        "gross_retained_revenue_usd": round(gross_retained, 2),
        "net_benefit_usd": round(net_benefit, 2),
        "roi_pct": round(roi_pct, 2) if roi_pct is not None else None,
        "break_even_save_rate": round(be_save_rate, 4) if be_save_rate is not None else None,
        "break_even_retention_months": round(be_months, 2) if be_months is not None else None,
        "scenario_label": "HYPOTHETICAL_SCENARIO_NOT_VALIDATED_FORECAST",
    }


def run_campaign_scenarios(
    prioritized_df: pd.DataFrame,
    scenarios: Iterable[CampaignConfig],
) -> pd.DataFrame:
    """Evaluate multiple hypothetical campaign scenarios into a comparison DataFrame."""
    return pd.DataFrame([simulate_campaign(prioritized_df, cfg) for cfg in scenarios])


def default_campaign_scenarios() -> list[CampaignConfig]:
    """Standard set of illustrative scenarios for dashboard comparison."""
    return [
        CampaignConfig(
            name="Conservative ($10k, 15% save, 6 mo)",
            contact_budget_usd=10_000.0,
            intervention_cost_usd=40.0,
            assumed_save_rate=0.15,
            retention_months=6.0,
            target_tiers=("High", "Critical"),
        ),
        CampaignConfig(
            name="Base Case ($20k, 25% save, 6 mo)",
            contact_budget_usd=20_000.0,
            intervention_cost_usd=40.0,
            assumed_save_rate=0.25,
            retention_months=6.0,
            target_tiers=("High", "Critical"),
        ),
        CampaignConfig(
            name="Rule-Based Costs ($20k, 25% save, 6 mo)",
            contact_budget_usd=20_000.0,
            use_recommended_cost=True,
            assumed_save_rate=0.25,
            retention_months=6.0,
            target_tiers=("Medium", "High", "Critical"),
        ),
        CampaignConfig(
            name="Optimistic ($35k, 35% save, 9 mo)",
            contact_budget_usd=35_000.0,
            intervention_cost_usd=40.0,
            assumed_save_rate=0.35,
            retention_months=9.0,
            target_tiers=("Medium", "High", "Critical"),
        ),
    ]
