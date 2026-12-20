"""Reusable model loading and churn scoring module (no training dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from retention.config import MODELS_DIR
from retention.features import prepare_feature_matrix

DEFAULT_MODEL_PATH = MODELS_DIR / "churn_model_pipeline.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"


def validate_threshold(threshold: float) -> float:
    """Validate that classification threshold is strictly within [0.0, 1.0]."""
    value = float(threshold)
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold!r}.")
    return value


def load_model_artifact(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the persisted pipeline artifact and its JSON metadata."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model artifact not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata file not found: {metadata_path}")

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def predict_churn(
    pipeline: Any,
    df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score customers with churn probabilities and binary predictions.

    Returns a DataFrame containing ``predicted_probability`` and ``predicted_churn``,
    preserving ``customer_id`` when present in ``df``.
    """
    thr = validate_threshold(threshold)
    X = prepare_feature_matrix(df)
    probs = np.asarray(pipeline.predict_proba(X)[:, 1], dtype="float64")

    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise RuntimeError("Model returned invalid probabilities outside [0.0, 1.0].")

    preds = (probs >= thr).astype("int64")

    result = pd.DataFrame(index=df.index)
    if "customer_id" in df.columns:
        result["customer_id"] = df["customer_id"].values
    result["predicted_probability"] = probs
    result["threshold_used"] = thr
    result["predicted_churn"] = preds
    return result
