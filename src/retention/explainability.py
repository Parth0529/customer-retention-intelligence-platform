"""SHAP explainability module for the calibrated XGBoost churn ensemble.

The saved model artifact (``models/churn_model_pipeline.joblib``) is a
``CalibratedClassifierCV`` wrapping 5 fold-fitted ``Pipeline(preprocessor, XGBClassifier)``
estimators with ``IsotonicRegression`` calibrators.

Important methodological distinction:
- ``shap.TreeExplainer`` produces **raw model margin (log-odds)** attributions for each
  fold's underlying ``XGBClassifier``. Averaging across the 5 folds yields exact
  additive explanations of the ensemble's average raw margin:
      mean(base_value) + sum(mean(shap_values)) == mean(raw_margin)
- Calibrated probabilities returned by ``pipeline.predict_proba(X)[:, 1]`` apply
  fold-specific non-linear isotonic regression before averaging. Therefore, raw
  margin SHAP values are **not** directly additive in calibrated probability space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from retention.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    prepare_feature_matrix,
)

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "tenure_months": "Tenure (months)",
    "monthly_charges": "Monthly Charges",
    "total_charges": "Total Charges",
    "is_senior_citizen": "Senior Citizen",
    "has_partner": "Has Partner",
    "has_dependents": "Has Dependents",
    "paperless_billing": "Paperless Billing",
    "gender": "Gender",
    "phone_service": "Phone Service",
    "multiple_lines": "Multiple Lines",
    "internet_service": "Internet Service",
    "online_security": "Online Security",
    "online_backup": "Online Backup",
    "device_protection": "Device Protection",
    "tech_support": "Tech Support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming Movies",
    "contract_type": "Contract Type",
    "payment_method": "Payment Method",
}

_ALL_ORIGINAL_FEATURES: tuple[str, ...] = (
    NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
)


@dataclass(frozen=True)
class CalibratedExplainerBundle:
    """Reusable per-fold SHAP TreeExplainers for a fitted ``CalibratedClassifierCV``."""

    preprocessors: tuple[Any, ...]
    explainers: tuple[shap.TreeExplainer, ...]
    classifiers: tuple[Any, ...]
    transformed_feature_names: tuple[str, ...]
    background_rows: int
    feature_perturbation: str


@dataclass(frozen=True)
class ShapExplanationResult:
    """Container for raw-margin and aggregated business-feature SHAP explanations."""

    customer_ids: list[str]
    transformed_feature_names: list[str]
    original_feature_names: list[str]
    shap_values_transformed: np.ndarray
    shap_values_original: np.ndarray
    base_value_raw_margin: float
    raw_margin_predictions: np.ndarray
    raw_uncalibrated_probabilities: np.ndarray
    calibrated_probabilities: np.ndarray
    additivity_max_abs_error: float
    n_folds: int
    feature_perturbation: str
    explanation_space: str = "raw_model_margin_log_odds"
    disclaimer: str = (
        "SHAP values explain the average raw margin (log-odds) of the 5 fold XGBoost "
        "classifiers. Final churn scores apply non-linear isotonic calibration before "
        "averaging and are therefore not directly additive with raw-margin SHAP values."
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def map_transformed_to_original_feature(transformed_name: str) -> str:
    """Map a ``ColumnTransformer`` output feature name back to its business feature."""
    if "__" not in transformed_name:
        return transformed_name

    prefix, remainder = transformed_name.split("__", 1)
    if prefix in {"num", "bin"}:
        return remainder

    if prefix == "cat":
        # Match longest known categorical feature name prefix (e.g. 'online_security_Yes').
        matches = [
            col
            for col in CATEGORICAL_FEATURES
            if remainder == col or remainder.startswith(f"{col}_")
        ]
        if matches:
            return max(matches, key=len)

    for col in _ALL_ORIGINAL_FEATURES:
        if remainder == col or remainder.startswith(f"{col}_"):
            return col
    return remainder


def _extract_calibrated_fold_pipelines(pipeline: Any) -> list[Any]:
    if not hasattr(pipeline, "calibrated_classifiers_"):
        raise TypeError(
            "Expected a fitted CalibratedClassifierCV with 'calibrated_classifiers_'."
        )
    folds = list(pipeline.calibrated_classifiers_)
    if not folds:
        raise ValueError("CalibratedClassifierCV contains no fitted fold classifiers.")
    return folds


def build_calibrated_ensemble_explainers(
    pipeline: Any,
    background_df: pd.DataFrame | None = None,
    max_background: int = 200,
    random_state: int = 42,
) -> CalibratedExplainerBundle:
    """Construct one ``shap.TreeExplainer`` per fold inside ``CalibratedClassifierCV``.

    When ``background_df`` is ``None``, uses ``tree_path_dependent`` (fast, exact,
    no background matrix required). When provided, samples at most ``max_background``
    rows deterministically for bounded memory/CPU interventional SHAP.
    """
    if max_background < 1:
        raise ValueError(f"max_background must be >= 1, got {max_background}.")

    folds = _extract_calibrated_fold_pipelines(pipeline)

    sampled_bg_X: pd.DataFrame | None = None
    if background_df is not None:
        X_bg = prepare_feature_matrix(background_df)
        if len(X_bg) > max_background:
            sampled_bg_X = X_bg.sample(n=max_background, random_state=random_state)
        else:
            sampled_bg_X = X_bg
        perturbation = "interventional"
        bg_rows = len(sampled_bg_X)
    else:
        perturbation = "tree_path_dependent"
        bg_rows = 0

    preprocessors: list[Any] = []
    explainers: list[shap.TreeExplainer] = []
    classifiers: list[Any] = []
    canonical_names: list[str] | None = None

    for fold_idx, cc in enumerate(folds):
        est = cc.estimator
        if not hasattr(est, "named_steps"):
            raise TypeError(
                f"Fold {fold_idx} estimator must be a sklearn Pipeline with named_steps."
            )
        pre = est.named_steps["preprocessor"]
        clf = est.named_steps["classifier"]
        fold_names = [str(n) for n in pre.get_feature_names_out()]
        if canonical_names is None:
            canonical_names = fold_names

        if sampled_bg_X is not None:
            bg_transformed = pre.transform(sampled_bg_X)
            explainer = shap.TreeExplainer(
                clf,
                data=bg_transformed,
                feature_perturbation="interventional",
                model_output="raw",
            )
        else:
            explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")

        preprocessors.append(pre)
        explainers.append(explainer)
        classifiers.append(clf)

    assert canonical_names is not None
    return CalibratedExplainerBundle(
        preprocessors=tuple(preprocessors),
        explainers=tuple(explainers),
        classifiers=tuple(classifiers),
        transformed_feature_names=tuple(canonical_names),
        background_rows=bg_rows,
        feature_perturbation=perturbation,
    )


def _align_fold_shap(
    fold_values: np.ndarray,
    fold_names: list[str],
    canonical_names: list[str],
    canonical_index: dict[str, int],
) -> np.ndarray:
    if fold_names == canonical_names:
        return fold_values
    aligned = np.zeros((fold_values.shape[0], len(canonical_names)), dtype="float64")
    for src_idx, name in enumerate(fold_names):
        dst_idx = canonical_index.get(name)
        if dst_idx is not None:
            aligned[:, dst_idx] = fold_values[:, src_idx]
    return aligned


def aggregate_shap_to_original_features(
    shap_values_transformed: np.ndarray,
    transformed_feature_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Aggregate one-hot encoded SHAP columns into their original business features.

    Preserves exact additivity: row sums are identical before and after aggregation.
    """
    n_rows = shap_values_transformed.shape[0]
    original_names: list[str] = []
    groups: dict[str, list[int]] = {}

    for idx, t_name in enumerate(transformed_feature_names):
        orig = map_transformed_to_original_feature(t_name)
        if orig not in groups:
            groups[orig] = []
            original_names.append(orig)
        groups[orig].append(idx)

    aggregated = np.zeros((n_rows, len(original_names)), dtype="float64")
    for col_idx, orig in enumerate(original_names):
        aggregated[:, col_idx] = shap_values_transformed[:, groups[orig]].sum(axis=1)

    return aggregated, original_names


def compute_shap_explanations(
    pipeline: Any,
    df: pd.DataFrame,
    explainer_bundle: CalibratedExplainerBundle | None = None,
    batch_size: int = 256,
) -> ShapExplanationResult:
    """Compute exact ensemble-averaged raw-margin SHAP values in bounded batches."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    X = prepare_feature_matrix(df)
    if "customer_id" in df.columns:
        customer_ids = [str(cid) for cid in df["customer_id"].tolist()]
    else:
        customer_ids = [str(idx) for idx in df.index.tolist()]

    if len(X) == 0:
        bundle = explainer_bundle or build_calibrated_ensemble_explainers(pipeline)
        t_names = list(bundle.transformed_feature_names)
        empty_t = np.zeros((0, len(t_names)), dtype="float64")
        empty_o, o_names = aggregate_shap_to_original_features(empty_t, t_names)
        return ShapExplanationResult(
            customer_ids=[],
            transformed_feature_names=t_names,
            original_feature_names=o_names,
            shap_values_transformed=empty_t,
            shap_values_original=empty_o,
            base_value_raw_margin=0.0,
            raw_margin_predictions=np.zeros(0, dtype="float64"),
            raw_uncalibrated_probabilities=np.zeros(0, dtype="float64"),
            calibrated_probabilities=np.zeros(0, dtype="float64"),
            additivity_max_abs_error=0.0,
            n_folds=len(bundle.explainers),
            feature_perturbation=bundle.feature_perturbation,
        )

    bundle = explainer_bundle or build_calibrated_ensemble_explainers(pipeline)
    canonical_names = list(bundle.transformed_feature_names)
    canonical_index = {name: i for i, name in enumerate(canonical_names)}
    n_rows = len(X)
    n_folds = len(bundle.explainers)

    shap_accum = np.zeros((n_rows, len(canonical_names)), dtype="float64")
    raw_margin_accum = np.zeros(n_rows, dtype="float64")
    base_value_sum = 0.0

    for pre, explainer, clf in zip(
        bundle.preprocessors, bundle.explainers, bundle.classifiers, strict=True
    ):
        fold_names = [str(n) for n in pre.get_feature_names_out()]

        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            Xt_batch = pre.transform(X.iloc[start:end])
            raw_batch = np.asarray(clf.predict(Xt_batch, output_margin=True), dtype="float64")
            sv_batch = np.asarray(explainer.shap_values(Xt_batch), dtype="float64")
            if sv_batch.ndim == 3:
                sv_batch = sv_batch[:, :, 1]
            sv_aligned = _align_fold_shap(sv_batch, fold_names, canonical_names, canonical_index)

            shap_accum[start:end] += sv_aligned
            raw_margin_accum[start:end] += raw_batch

        # Read expected_value after shap_values() because SHAP populates it lazily on first call.
        ev = explainer.expected_value
        base_value_sum += float(np.asarray(ev).reshape(-1)[0])

    shap_avg = shap_accum / float(n_folds)
    raw_margin_avg = raw_margin_accum / float(n_folds)
    base_value_avg = base_value_sum / float(n_folds)

    reconstructed = base_value_avg + shap_avg.sum(axis=1)
    additivity_err = float(np.max(np.abs(reconstructed - raw_margin_avg)))

    calibrated_probs = np.asarray(pipeline.predict_proba(X)[:, 1], dtype="float64")
    uncalibrated_probs = _sigmoid(raw_margin_avg)

    shap_orig, original_names = aggregate_shap_to_original_features(shap_avg, canonical_names)

    return ShapExplanationResult(
        customer_ids=customer_ids,
        transformed_feature_names=canonical_names,
        original_feature_names=original_names,
        shap_values_transformed=shap_avg,
        shap_values_original=shap_orig,
        base_value_raw_margin=base_value_avg,
        raw_margin_predictions=raw_margin_avg,
        raw_uncalibrated_probabilities=uncalibrated_probs,
        calibrated_probabilities=calibrated_probs,
        additivity_max_abs_error=additivity_err,
        n_folds=n_folds,
        feature_perturbation=bundle.feature_perturbation,
    )


def compute_global_feature_importance(
    result: ShapExplanationResult,
    level: str = "original",
) -> pd.DataFrame:
    """Rank features globally by mean absolute raw-margin SHAP contribution."""
    if level == "original":
        values = result.shap_values_original
        names = result.original_feature_names
    elif level == "transformed":
        values = result.shap_values_transformed
        names = result.transformed_feature_names
    else:
        raise ValueError(f"level must be 'original' or 'transformed', got {level!r}.")

    mean_abs = np.mean(np.abs(values), axis=0) if len(values) > 0 else np.zeros(len(names))
    mean_signed = np.mean(values, axis=0) if len(values) > 0 else np.zeros(len(names))
    total_abs = float(np.sum(mean_abs))

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        orig_name = name if level == "original" else map_transformed_to_original_feature(name)
        m_abs = float(mean_abs[idx])
        rows.append(
            {
                "feature_level": level,
                "feature_name": name,
                "original_feature": orig_name,
                "display_name": FEATURE_DISPLAY_NAMES.get(orig_name, orig_name),
                "mean_abs_shap": m_abs,
                "mean_shap": float(mean_signed[idx]),
                "pct_of_total_abs_shap": (m_abs / total_abs * 100.0) if total_abs > 0 else 0.0,
            }
        )

    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out.insert(0, "importance_rank", np.arange(1, len(out) + 1))
    return out


def explain_customer(
    result: ShapExplanationResult,
    customer_id: str,
    top_n: int = 5,
    level: str = "original",
) -> dict[str, Any]:
    """Return structured individual explanation separating positive & negative risk drivers."""
    if customer_id not in result.customer_ids:
        raise KeyError(f"Customer '{customer_id}' not found in SHAP explanation result.")
    idx = result.customer_ids.index(customer_id)

    if level == "original":
        values = result.shap_values_original[idx]
        names = result.original_feature_names
    elif level == "transformed":
        values = result.shap_values_transformed[idx]
        names = result.transformed_feature_names
    else:
        raise ValueError(f"level must be 'original' or 'transformed', got {level!r}.")

    contributions = [
        {
            "feature_name": name,
            "display_name": FEATURE_DISPLAY_NAMES.get(
                map_transformed_to_original_feature(name), name
            ),
            "shap_value_raw_margin": float(val),
            "direction": "increases_risk" if val > 0 else "decreases_risk",
        }
        for name, val in zip(names, values, strict=True)
    ]

    pos_drivers = sorted(
        (c for c in contributions if c["shap_value_raw_margin"] > 0),
        key=lambda c: c["shap_value_raw_margin"],
        reverse=True,
    )[:top_n]
    neg_drivers = sorted(
        (c for c in contributions if c["shap_value_raw_margin"] < 0),
        key=lambda c: c["shap_value_raw_margin"],
    )[:top_n]

    raw_margin = float(result.raw_margin_predictions[idx])
    shap_sum = float(np.sum(values))
    return {
        "customer_id": customer_id,
        "explanation_space": result.explanation_space,
        "base_value_raw_margin": result.base_value_raw_margin,
        "raw_margin_prediction": raw_margin,
        "reconstructed_raw_margin": result.base_value_raw_margin + shap_sum,
        "additivity_abs_error": abs((result.base_value_raw_margin + shap_sum) - raw_margin),
        "raw_uncalibrated_probability": float(result.raw_uncalibrated_probabilities[idx]),
        "calibrated_probability": float(result.calibrated_probabilities[idx]),
        "top_risk_drivers": pos_drivers,
        "top_protective_drivers": neg_drivers,
        "disclaimer": result.disclaimer,
    }


def extract_customer_driver_summaries(
    result: ShapExplanationResult,
    top_n: int = 3,
) -> pd.DataFrame:
    """Build a compact DataFrame of top positive/negative original-feature drivers per row."""
    records: list[dict[str, Any]] = []
    names = result.original_feature_names

    for idx, cid in enumerate(result.customer_ids):
        vals = result.shap_values_original[idx]
        pos_idx = [i for i in np.argsort(-vals) if vals[i] > 0][:top_n]
        neg_idx = [i for i in np.argsort(vals) if vals[i] < 0][:top_n]

        top_pos = [
            {
                "feature": names[i],
                "display_name": FEATURE_DISPLAY_NAMES.get(names[i], names[i]),
                "shap_raw_margin": round(float(vals[i]), 5),
            }
            for i in pos_idx
        ]
        top_neg = [
            {
                "feature": names[i],
                "display_name": FEATURE_DISPLAY_NAMES.get(names[i], names[i]),
                "shap_raw_margin": round(float(vals[i]), 5),
            }
            for i in neg_idx
        ]
        records.append(
            {
                "customer_id": cid,
                "raw_margin_logit": float(result.raw_margin_predictions[idx]),
                "raw_uncalibrated_probability": float(result.raw_uncalibrated_probabilities[idx]),
                "top_risk_drivers": top_pos,
                "top_protective_drivers": top_neg,
            }
        )

    return pd.DataFrame(records)
