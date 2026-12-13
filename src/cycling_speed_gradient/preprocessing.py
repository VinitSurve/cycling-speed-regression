"""Feature preprocessing utilities for cycling speed regression."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def build_feature_matrix_and_target(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract validated 2D feature matrix X and 1D target vector y from a DataFrame."""
    missing = [col for col in [*features, target] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    X = df[list(features)].to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.float64)

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Feature matrix X and target y must contain only finite numbers.")

    return X, y


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate feature means and standard deviations from training data.

    Parameters
    ----------
    X : numpy.ndarray
        Training feature matrix with shape (n_samples, n_features).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Feature means and standard deviations.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")

    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0)

    if np.any(stds <= 1e-12):
        raise ValueError("Cannot standardize a constant or near-constant feature.")

    return means, stds


def transform_features(
    X: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Standardize features using previously calculated training statistics."""
    X_arr = np.asarray(X, dtype=np.float64)
    means_arr = np.asarray(means, dtype=np.float64)
    stds_arr = np.asarray(stds, dtype=np.float64)

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if X_arr.shape[1] != means_arr.shape[0] or stds_arr.shape != means_arr.shape:
        raise ValueError("Feature dimension mismatch with standardization parameters.")
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(means_arr)) or not np.all(np.isfinite(stds_arr)):
        raise ValueError("Inputs and standardization statistics must be finite.")
    if np.any(stds_arr <= 1e-12):
        raise ValueError("Standard deviations must be strictly positive.")

    return (X_arr - means_arr) / stds_arr


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Add a leading column of ones for the regression intercept."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    return np.column_stack((np.ones(X_arr.shape[0], dtype=np.float64), X_arr))


def unstandardize_coefficients(
    beta: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Convert standardized coefficients [b0, b1, ...] back to original feature units."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    means_arr = np.asarray(means, dtype=np.float64)
    stds_arr = np.asarray(stds, dtype=np.float64)

    if beta_arr.ndim != 1 or beta_arr.shape[0] != means_arr.shape[0] + 1:
        raise ValueError("Coefficient vector length must equal n_features + 1.")
    if np.any(stds_arr <= 1e-12):
        raise ValueError("Standard deviations must be strictly positive.")

    slopes = beta_arr[1:] / stds_arr
    intercept = float(beta_arr[0] - np.sum(beta_arr[1:] * means_arr / stds_arr))
    return intercept, slopes
