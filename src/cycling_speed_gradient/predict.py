"""Prediction interface for the trained cycling speed multiple linear regression model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cycling_speed_gradient.config import (
    MAX_RIDER_WEIGHT_KG,
    MAX_ROAD_GRADIENT_PCT,
    MIN_RIDER_WEIGHT_KG,
    MIN_ROAD_GRADIENT_PCT,
    PROJECT_ROOT,
)
from cycling_speed_gradient.preprocessing import add_intercept, transform_features
from cycling_speed_gradient.regression import predict as linear_predict

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "final_model.json"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and validate saved model parameters and training standardization statistics."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found: {path}")

    with open(path, encoding="utf-8") as fh:
        model = json.load(fh)

    required_top = {"features", "standardization", "standardized_coefficients"}
    missing = required_top - set(model.keys())
    if missing:
        raise ValueError(f"Model artifact missing required keys: {sorted(missing)}")

    std_block = model["standardization"]
    means = np.asarray(std_block.get("means", []), dtype=np.float64)
    stds = np.asarray(std_block.get("standard_deviations", []), dtype=np.float64)
    beta = np.asarray(model["standardized_coefficients"], dtype=np.float64)

    if means.ndim != 1 or stds.shape != means.shape or beta.shape != (means.shape[0] + 1,):
        raise ValueError("Model standardization dimensions do not match coefficient vector.")
    if not (np.all(np.isfinite(means)) and np.all(np.isfinite(stds)) and np.all(np.isfinite(beta))):
        raise ValueError("Model parameters must all be finite.")
    if np.any(stds <= 1e-12):
        raise ValueError("Model standard deviations must be strictly positive.")

    return model


def _coerce_numeric_array(value: float | Sequence[float] | np.ndarray, name: str) -> tuple[np.ndarray, bool]:
    """Convert scalar or sequence input to validated 1D float64 array."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric value, not boolean.")
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric value, not string.")

    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid numeric values.") from exc

    is_scalar = arr.ndim == 0
    arr_1d = np.atleast_1d(arr)
    if arr_1d.ndim != 1 or arr_1d.size == 0:
        raise ValueError(f"{name} must be a scalar or non-empty 1D sequence.")
    if not np.all(np.isfinite(arr_1d)):
        raise ValueError(f"{name} must contain only finite numbers (no NaN or inf).")

    return arr_1d, is_scalar


def predict_speed(
    road_gradient: float | Sequence[float] | np.ndarray,
    rider_weight: float | Sequence[float] | np.ndarray,
    *,
    model: dict[str, Any] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    enforce_physical_bounds: bool = True,
) -> float | np.ndarray:
    """
    Predict average cycling speed (km/h) given road gradient (%) and rider weight (kg).

    Supports scalar inputs (returns float) or equal-length sequences (returns np.ndarray).
    """
    loaded_model = load_model(model_path) if model is None else model

    grad_arr, grad_scalar = _coerce_numeric_array(road_gradient, "road_gradient")
    weight_arr, weight_scalar = _coerce_numeric_array(rider_weight, "rider_weight")

    if grad_arr.size != weight_arr.size:
        raise ValueError(
            f"road_gradient length ({grad_arr.size}) must match rider_weight length ({weight_arr.size})."
        )

    if np.any(weight_arr <= 0.0):
        raise ValueError("rider_weight must be strictly positive (> 0 kg).")

    if enforce_physical_bounds:
        if np.any((grad_arr < MIN_ROAD_GRADIENT_PCT) | (grad_arr > MAX_ROAD_GRADIENT_PCT)):
            raise ValueError(
                f"road_gradient must fall within [{MIN_ROAD_GRADIENT_PCT}, {MAX_ROAD_GRADIENT_PCT}] %."
            )
        if np.any((weight_arr < MIN_RIDER_WEIGHT_KG) | (weight_arr > MAX_RIDER_WEIGHT_KG)):
            raise ValueError(
                f"rider_weight must fall within [{MIN_RIDER_WEIGHT_KG}, {MAX_RIDER_WEIGHT_KG}] kg."
            )

    means = np.asarray(loaded_model["standardization"]["means"], dtype=np.float64)
    stds = np.asarray(loaded_model["standardization"]["standard_deviations"], dtype=np.float64)
    beta = np.asarray(loaded_model["standardized_coefficients"], dtype=np.float64)

    X_raw = np.column_stack((grad_arr, weight_arr))
    X_scaled = add_intercept(transform_features(X_raw, means, stds))
    preds = linear_predict(X_scaled, beta)

    if not np.all(np.isfinite(preds)):
        raise FloatingPointError("Model produced non-finite prediction.")

    if grad_scalar and weight_scalar:
        return float(preds[0])
    return preds


def main() -> None:
    """CLI entrypoint for single-observation cycling speed prediction."""
    parser = argparse.ArgumentParser(
        description="Predict average cycling speed (km/h) from road gradient (%) and rider weight (kg)."
    )
    parser.add_argument("--gradient", type=float, required=True, help="Road gradient in %")
    parser.add_argument("--weight", type=float, required=True, help="Rider weight in kg")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved final_model.json",
    )
    args = parser.parse_args()

    pred = predict_speed(
        road_gradient=args.gradient,
        rider_weight=args.weight,
        model_path=args.model_path,
    )
    print(
        f"Predicted average speed for gradient={args.gradient:.2f}% "
        f"and weight={args.weight:.2f} kg: {pred:.4f} km/h"
    )


if __name__ == "__main__":
    main()
