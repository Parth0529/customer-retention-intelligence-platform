"""Leak-free ML training, tuning, calibration, threshold analysis, and evaluation.

Key discipline:
- Stratified 80:20 train-test split (random_state=42) precedes all fitting.
- All preprocessing lives inside scikit-learn Pipelines fitted per CV fold.
- Model selection uses 5-fold stratified CV Average Precision on training data.
- Probability calibration and business threshold optimization use training-side
  out-of-fold predictions ONLY, and are frozen prior to held-out test evaluation.
- Retrospective cross-sectional snapshot caveat is persisted with model metadata.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from retention.config import (  # noqa: E402
    DEFAULT_CLEANED_DATA_PATH,
    DEFAULT_QUALITY_REPORT_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
)
from retention.features import (  # noqa: E402
    ALL_INPUT_FEATURES,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    get_transformed_feature_names,
    split_features_and_target,
)
from retention.predict import (  # noqa: E402
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    load_model_artifact,
    predict_churn,
)

LOGGER = logging.getLogger(__name__)

MODEL_VERSION = "v1.0.0"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CALIBRATION_IMPROVEMENT_TOL = 0.001

SPLIT_IDS_PATH = MODELS_DIR / "split_ids.json"
FIGURES_DIR = MODELS_DIR / "figures"
PREDICTIONS_CSV_PATH = PROCESSED_DATA_DIR / "churn_predictions_v1.csv"

# Illustrative, configurable retention cost-benefit assumptions (NOT measured outcomes)
DEFAULT_COST_ASSUMPTIONS: dict[str, float] = {
    "cost_per_contact_usd": 40.0,
    "assumed_save_rate": 0.25,
    "assumed_retention_months": 6.0,
}


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate comprehensive binary classification and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    avg_churned_monthly_charges_train: float,
    cost_assumptions: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Sweep thresholds and compute classification + illustrative net benefit metrics."""
    assumptions = cost_assumptions or DEFAULT_COST_ASSUMPTIONS
    cost_per_contact = float(assumptions["cost_per_contact_usd"])
    save_rate = float(assumptions["assumed_save_rate"])
    retention_months = float(assumptions["assumed_retention_months"])
    gross_value_per_saved = avg_churned_monthly_charges_train * retention_months

    rows: list[dict[str, float | int]] = []
    for thr in np.round(np.arange(0.10, 0.91, 0.01), 2):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
        flagged = tp + fp
        illustrative_gross_benefit = tp * save_rate * gross_value_per_saved
        illustrative_cost = flagged * cost_per_contact
        illustrative_net_benefit = illustrative_gross_benefit - illustrative_cost

        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "flagged_customers": flagged,
                "illustrative_net_benefit_usd": round(illustrative_net_benefit, 2),
            }
        )

    return pd.DataFrame(rows)


def _build_model_specs(scale_pos_weight: float) -> list[dict[str, Any]]:
    """Define candidate models and laptop-friendly CPU tuning grids."""
    return [
        {
            "name": "DummyClassifier",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    ("classifier", DummyClassifier(strategy="most_frequent")),
                ]
            ),
            "param_grid": None,
        },
        {
            "name": "LogisticRegression",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
            },
        },
        {
            "name": "RandomForest",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [2, 5],
            },
        },
        {
            "name": "XGBoost",
            "pipeline": Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            tree_method="hist",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__subsample": [0.8],
                "classifier__colsample_bytree": [0.8],
            },
        },
    ]


def _save_figures(
    cv_summary: dict[str, dict[str, float]],
    test_results: dict[str, dict[str, Any]],
    test_probs: dict[str, np.ndarray],
    y_test: np.ndarray,
    y_train: np.ndarray,
    cal_oof_probs: dict[str, np.ndarray],
    threshold_df: pd.DataFrame,
    selected_model_name: str,
    selected_calibration: str,
    selected_threshold: float,
    figures_dir: Path,
) -> list[str]:
    """Generate and save all Phase 4 evaluation figures as crisp PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    saved_paths: list[str] = []

    palette = {
        "DummyClassifier": "#9CA3AF",
        "LogisticRegression": "#2E86AB",
        "RandomForest": "#EDAE49",
        "XGBoost": "#D1495B",
    }

    # 1. Model performance comparison (CV AP vs held-out metrics)
    names = list(test_results.keys())
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 5.2))
    metrics_to_plot = [
        ("CV Avg Prec", [cv_summary[n]["average_precision"] for n in names], "#1F2937"),
        ("Test Avg Prec", [test_results[n]["average_precision"] for n in names], "#D1495B"),
        ("Test ROC-AUC", [test_results[n]["roc_auc"] for n in names], "#2E86AB"),
        ("Test F1 (0.50)", [test_results[n]["f1"] for n in names], "#EDAE49"),
    ]
    for idx, (label, vals, color) in enumerate(metrics_to_plot):
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=label, color=color)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (5-Fold CV & Held-Out Test Set)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    fig.tight_layout()
    p1 = figures_dir / "model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. ROC curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name in names:
        fpr, tpr, _ = roc_curve(y_test, test_probs[name])
        auc = test_results[name]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=palette[name], lw=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", lw=1.2, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Held-Out Test Set")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p2 = figures_dir / "roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Precision-Recall curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    prevalence = float(np.mean(y_test))
    for name in names:
        prec, rec, _ = precision_recall_curve(y_test, test_probs[name])
        ap = test_results[name]["average_precision"]
        ax.plot(rec, prec, label=f"{name} (AP = {ap:.3f})", color=palette[name], lw=2)
    ax.axhline(
        prevalence,
        linestyle="--",
        color="#6B7280",
        lw=1.2,
        label=f"Prevalence ({prevalence:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision-Recall Curves — Held-Out Test Set")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p3 = figures_dir / "precision_recall_curves.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Confusion matrices (selected model: default 0.50 vs frozen threshold)
    sel_probs = test_probs[selected_model_name]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, thr, subtitle in [
        (axes[0], 0.50, f"{selected_model_name} (Default t = 0.50)"),
        (
            axes[1],
            selected_threshold,
            f"{selected_model_name} (Frozen t = {selected_threshold:.2f})",
        ),
    ]:
        cm = confusion_matrix(y_test, (sel_probs >= thr).astype(int), labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Churned"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(subtitle)
    fig.suptitle("Held-Out Test Confusion Matrices", y=1.02)
    fig.tight_layout()
    p4 = figures_dir / "confusion_matrices.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Probability calibration curves (training-side OOF comparison)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    cal_colors = {"none": "#D1495B", "sigmoid": "#2E86AB", "isotonic": "#EDAE49"}
    for method, probs in cal_oof_probs.items():
        frac_pos, mean_pred = calibration_curve(y_train, probs, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_train, probs)
        tag = " (selected)" if method == selected_calibration else ""
        ax.plot(
            mean_pred,
            frac_pos,
            marker="o",
            lw=2,
            color=cal_colors[method],
            label=f"{method.capitalize()}{tag} (Brier = {brier:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", lw=1.2, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title(f"OOF Calibration Curves — {selected_model_name} (Training Set)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p5 = figures_dir / "calibration_curves.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p5))

    # 6. Threshold analysis (OOF metrics + illustrative net benefit)
    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
    ax1.plot(
        threshold_df["threshold"],
        threshold_df["precision"],
        label="Precision",
        color="#2E86AB",
        lw=2,
    )
    ax1.plot(
        threshold_df["threshold"],
        threshold_df["recall"],
        label="Recall",
        color="#D1495B",
        lw=2,
    )
    ax1.plot(threshold_df["threshold"], threshold_df["f1"], label="F1-Score", color="#1F2937", lw=2)
    ax1.set_xlabel("Classification Threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(
        threshold_df["threshold"],
        threshold_df["illustrative_net_benefit_usd"],
        label="Illustrative Net Benefit (USD)",
        color="#EDAE49",
        lw=2.2,
        linestyle="-.",
    )
    ax2.set_ylabel("Illustrative Net Benefit (USD, Assumed Inputs)")
    ax1.axvline(
        selected_threshold,
        color="#111827",
        linestyle="--",
        lw=1.4,
        label=f"Frozen Threshold ({selected_threshold:.2f})",
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5, frameon=True)
    ax1.set_title(
        f"Training-Side OOF Threshold Analysis — {selected_model_name} "
        "(Assumptions ≠ Measured ROI)"
    )
    fig.tight_layout()
    p6 = figures_dir / "threshold_analysis.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p6))

    return saved_paths


def _get_package_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "joblib", "matplotlib")
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def run_training_pipeline(
    data_path: Path = DEFAULT_CLEANED_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    split_ids_path: Path = SPLIT_IDS_PATH,
    predictions_csv_path: Path = PREDICTIONS_CSV_PATH,
    figures_dir: Path = FIGURES_DIR,
    cost_assumptions: dict[str, float] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute end-to-end training, calibration, threshold freeze, evaluation, and saving."""
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    dataset_sha256 = compute_sha256(Path(data_path))
    raw_sha256 = None
    if DEFAULT_QUALITY_REPORT_PATH.exists():
        qr = json.loads(DEFAULT_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
        raw_sha256 = qr.get("source_file", {}).get("sha256")

    X, y = split_features_and_target(df)
    customer_ids = df["customer_id"].astype(str)

    # Reproducible stratified 80:20 train-test split BEFORE any fitting or tuning
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].to_numpy(), y.iloc[test_idx].to_numpy()
    train_ids = customer_ids.iloc[train_idx].tolist()
    test_ids = customer_ids.iloc[test_idx].tolist()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
        "neg_brier_score": "neg_brier_score",
    }

    specs = _build_model_specs(scale_pos_weight=scale_pos_weight)
    tuned_estimators: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict[str, Any]] = {}
    cv_summary: dict[str, dict[str, float]] = {}

    LOGGER.info(
        "Split complete: train=%d (%.2f%% churn), test=%d (%.2f%% churn), scale_pos_weight=%.3f",
        len(train_idx),
        float(np.mean(y_train) * 100),
        len(test_idx),
        float(np.mean(y_test) * 100),
        scale_pos_weight,
    )

    for spec in specs:
        name = spec["name"]
        base_pipe = spec["pipeline"]
        grid = spec["param_grid"]
        t0 = time.perf_counter()

        if grid is not None:
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=grid,
                scoring="average_precision",
                cv=skf,
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = clone(search.best_estimator_)
            best_params = dict(search.best_params_)
        else:
            best_pipe = clone(base_pipe)
            best_params = {"strategy": "most_frequent"}

        cv_res = cross_validate(best_pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=1)
        elapsed = time.perf_counter() - t0

        cv_summary[name] = {
            "average_precision": round(float(np.mean(cv_res["test_average_precision"])), 4),
            "average_precision_std": round(float(np.std(cv_res["test_average_precision"])), 4),
            "roc_auc": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "f1": round(float(np.mean(cv_res["test_f1"])), 4),
            "precision": round(float(np.mean(cv_res["test_precision"])), 4),
            "recall": round(float(np.mean(cv_res["test_recall"])), 4),
            "balanced_accuracy": round(float(np.mean(cv_res["test_balanced_accuracy"])), 4),
            "accuracy": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "brier_score": round(float(-np.mean(cv_res["test_neg_brier_score"])), 4),
            "cv_tuning_time_sec": round(elapsed, 2),
        }
        tuned_estimators[name] = best_pipe
        best_params_map[name] = best_params
        LOGGER.info(
            "CV finished for %s: AP=%.4f (+/- %.4f), ROC-AUC=%.4f, Brier=%.4f (%.2fs)",
            name,
            cv_summary[name]["average_precision"],
            cv_summary[name]["average_precision_std"],
            cv_summary[name]["roc_auc"],
            cv_summary[name]["brier_score"],
            elapsed,
        )

    # Select winning model strictly by training CV Average Precision (excluding DummyClassifier)
    candidates = [n for n in cv_summary if n != "DummyClassifier"]
    selected_model_name = max(candidates, key=lambda n: cv_summary[n]["average_precision"])
    winning_base_pipe = tuned_estimators[selected_model_name]
    LOGGER.info(
        "Selected best model by CV Average Precision: %s (AP=%.4f)",
        selected_model_name,
        cv_summary[selected_model_name]["average_precision"],
    )

    # Calibration assessment strictly on training-side OOF predictions
    oof_raw = cross_val_predict(
        clone(winning_base_pipe), X_train, y_train, cv=skf, method="predict_proba", n_jobs=1
    )[:, 1]
    cal_oof_probs: dict[str, np.ndarray] = {"none": oof_raw}
    cal_brier: dict[str, float] = {"none": round(float(brier_score_loss(y_train, oof_raw)), 4)}

    for method in ("sigmoid", "isotonic"):
        cal_pipe = CalibratedClassifierCV(
            estimator=clone(winning_base_pipe),
            method=method,
            cv=3,
        )
        oof_cal = cross_val_predict(
            cal_pipe, X_train, y_train, cv=skf, method="predict_proba", n_jobs=1
        )[:, 1]
        cal_oof_probs[method] = oof_cal
        cal_brier[method] = round(float(brier_score_loss(y_train, oof_cal)), 4)

    best_cal_method = min(("sigmoid", "isotonic"), key=lambda m: cal_brier[m])
    if cal_brier[best_cal_method] < cal_brier["none"] - CALIBRATION_IMPROVEMENT_TOL:
        selected_calibration = best_cal_method
        final_estimator: Any = CalibratedClassifierCV(
            estimator=clone(winning_base_pipe),
            method=best_cal_method,
            cv=5,
        )
        selected_oof_probs = cal_oof_probs[best_cal_method]
    else:
        selected_calibration = "none"
        final_estimator = clone(winning_base_pipe)
        selected_oof_probs = oof_raw

    LOGGER.info(
        "Calibration Brier scores (OOF): %s -> selected=%s",
        cal_brier,
        selected_calibration,
    )

    # Threshold optimization strictly on training-side OOF predictions (frozen BEFORE test eval)
    assumptions = dict(cost_assumptions or DEFAULT_COST_ASSUMPTIONS)
    avg_churned_monthly_train = float(
        df.iloc[train_idx].loc[df.iloc[train_idx][TARGET_COLUMN] == 1, "monthly_charges"].mean()
    )
    threshold_df = evaluate_thresholds(
        y_true=y_train,
        y_prob=selected_oof_probs,
        avg_churned_monthly_charges_train=avg_churned_monthly_train,
        cost_assumptions=assumptions,
    )
    best_f1_row = threshold_df.loc[threshold_df["f1"].idxmax()]
    best_biz_row = threshold_df.loc[threshold_df["illustrative_net_benefit_usd"].idxmax()]
    selected_threshold = float(best_biz_row["threshold"])
    LOGGER.info(
        "Frozen threshold from OOF analysis: %.2f (OOF F1-optimal=%.2f)",
        selected_threshold,
        float(best_f1_row["threshold"]),
    )

    # Final training & single held-out test evaluation (no further tuning or selection)
    fit_times: dict[str, float] = {}
    infer_times: dict[str, float] = {}
    test_results_default: dict[str, dict[str, Any]] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for name, pipe in tuned_estimators.items():
        if name == selected_model_name:
            estimator_to_fit = final_estimator
        else:
            estimator_to_fit = clone(pipe)

        t_fit = time.perf_counter()
        estimator_to_fit.fit(X_train, y_train)
        fit_times[name] = round(time.perf_counter() - t_fit, 4)

        t_inf = time.perf_counter()
        probs = estimator_to_fit.predict_proba(X_test)[:, 1]
        infer_times[name] = round(time.perf_counter() - t_inf, 4)

        test_probs_map[name] = np.asarray(probs, dtype="float64")
        metrics = compute_classification_metrics(y_test, test_probs_map[name], threshold=0.50)
        metrics["fit_time_sec"] = fit_times[name]
        metrics["inference_time_sec"] = infer_times[name]
        test_results_default[name] = metrics

        if name == selected_model_name:
            fitted_selected_model = estimator_to_fit

    selected_test_at_frozen = compute_classification_metrics(
        y_test, test_probs_map[selected_model_name], threshold=selected_threshold
    )
    selected_test_at_frozen["fit_time_sec"] = fit_times[selected_model_name]
    selected_test_at_frozen["inference_time_sec"] = infer_times[selected_model_name]

    selected_oof_at_default = compute_classification_metrics(
        y_train, selected_oof_probs, threshold=0.50
    )
    selected_oof_at_frozen = compute_classification_metrics(
        y_train, selected_oof_probs, threshold=selected_threshold
    )

    # Extract transformed feature names cleanly from a fitted preprocessor
    if selected_calibration != "none":
        sample_pre = fitted_selected_model.calibrated_classifiers_[0].estimator.named_steps[
            "preprocessor"
        ]
    else:
        sample_pre = fitted_selected_model.named_steps["preprocessor"]
    transformed_feature_names = get_transformed_feature_names(sample_pre)

    # Save figures
    figure_paths = _save_figures(
        cv_summary=cv_summary,
        test_results=test_results_default,
        test_probs=test_probs_map,
        y_test=y_test,
        y_train=y_train,
        cal_oof_probs=cal_oof_probs,
        threshold_df=threshold_df,
        selected_model_name=selected_model_name,
        selected_calibration=selected_calibration,
        selected_threshold=selected_threshold,
        figures_dir=figures_dir,
    )

    # Save artifacts
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_selected_model, model_path, compress=3)

    split_payload = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "train_customer_ids": train_ids,
        "test_customer_ids": test_ids,
    }
    split_ids_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "selected_model": selected_model_name,
        "selection_metric": "cross_validated_average_precision",
        "calibration_method": selected_calibration,
        "calibration_oof_brier_scores": cal_brier,
        "selected_threshold": selected_threshold,
        "oof_f1_optimal_threshold": float(best_f1_row["threshold"]),
        "threshold_cost_assumptions": {
            **assumptions,
            "avg_churned_monthly_charges_train_usd": round(avg_churned_monthly_train, 2),
            "gross_value_per_saved_customer_usd": round(
                avg_churned_monthly_train * assumptions["assumed_retention_months"], 2
            ),
            "disclaimer": (
                "Illustrative assumptions only — not measured retention costs, "
                "save rates, or validated ROI."
            ),
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "scale_pos_weight_train": round(scale_pos_weight, 4),
        "split_summary": {
            "train_rows": len(train_idx),
            "train_churned": pos_count,
            "train_retained": neg_count,
            "train_churn_rate_pct": round(float(np.mean(y_train) * 100), 2),
            "test_rows": len(test_idx),
            "test_churned": int(y_test.sum()),
            "test_retained": int((y_test == 0).sum()),
            "test_churn_rate_pct": round(float(np.mean(y_test) * 100), 2),
        },
        "dataset_hashes": {
            "cleaned_csv_sha256": dataset_sha256,
            "raw_csv_sha256": raw_sha256,
        },
        "features": {
            "target_column": TARGET_COLUMN,
            "excluded_columns": list(EXCLUDED_COLUMNS),
            "numeric_features": list(NUMERIC_FEATURES),
            "boolean_features": list(BOOLEAN_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "input_feature_names": list(ALL_INPUT_FEATURES),
            "transformed_feature_names": transformed_feature_names,
            "transformed_feature_count": len(transformed_feature_names),
        },
        "best_hyperparameters": best_params_map,
        "cv_results": cv_summary,
        "held_out_test_results_default_0_50": test_results_default,
        "selected_model_oof_default_0_50": selected_oof_at_default,
        "selected_model_oof_frozen_threshold": selected_oof_at_frozen,
        "selected_model_test_frozen_threshold": selected_test_at_frozen,
        "package_versions": _get_package_versions(),
        "saved_figures": figure_paths,
        "limitations": [
            "IBM Telco dataset is a retrospective cross-sectional snapshot, "
            "not a prospective forecasting dataset.",
            "Random stratified split evaluates cross-sectional generalization, "
            "not future temporal forecasting performance.",
            "Earlier Phase 3 EDA examined the full dataset prior to modeling.",
            "No independent external dataset validation has been performed.",
            "total_charges reflects cumulative snapshot billing; retained as a snapshot feature "
            "and correlated with tenure_months.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Verify saved model reloads cleanly and matches in-memory test predictions exactly
    reloaded_pipe, _ = load_model_artifact(model_path=model_path, metadata_path=metadata_path)
    reloaded_df = predict_churn(reloaded_pipe, df.iloc[test_idx], threshold=selected_threshold)
    if not np.allclose(
        reloaded_df["predicted_probability"].to_numpy(),
        test_probs_map[selected_model_name],
        atol=1e-12,
    ):
        raise RuntimeError("Reloaded model artifact predictions do not match in-memory model.")
    LOGGER.info("Verified reloaded joblib artifact matches original predictions (atol=1e-12).")

    # Build honest out-of-sample prediction frame (train_oof + test_holdout)
    train_preds_df = pd.DataFrame(
        {
            "customer_id": train_ids,
            "model_version": MODEL_VERSION,
            "model_name": selected_model_name,
            "evaluation_split": "train_oof",
            "predicted_probability": np.round(selected_oof_probs, 6),
            "threshold_used": round(selected_threshold, 4),
            "predicted_churn": (selected_oof_probs >= selected_threshold).astype("int64"),
        }
    )
    test_preds_df = pd.DataFrame(
        {
            "customer_id": test_ids,
            "model_version": MODEL_VERSION,
            "model_name": selected_model_name,
            "evaluation_split": "test_holdout",
            "predicted_probability": np.round(test_probs_map[selected_model_name], 6),
            "threshold_used": round(selected_threshold, 4),
            "predicted_churn": (test_probs_map[selected_model_name] >= selected_threshold).astype(
                "int64"
            ),
        }
    )
    predictions_df = pd.concat([train_preds_df, test_preds_df], ignore_index=True)
    predictions_csv_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(predictions_csv_path, index=False)
    LOGGER.info(
        "Saved %d out-of-sample predictions to %s",
        len(predictions_df),
        predictions_csv_path,
    )

    return metadata, predictions_df


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    metadata, _ = run_training_pipeline()
    LOGGER.info(
        "Training complete: selected=%s, calibration=%s, threshold=%.2f, "
        "test_AP=%.4f, test_ROC=%.4f",
        metadata["selected_model"],
        metadata["calibration_method"],
        metadata["selected_threshold"],
        metadata["selected_model_test_frozen_threshold"]["average_precision"],
        metadata["selected_model_test_frozen_threshold"]["roc_auc"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
