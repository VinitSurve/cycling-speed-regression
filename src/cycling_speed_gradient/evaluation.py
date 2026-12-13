"""Evaluation metrics and residual diagnostics for regression models."""

from __future__ import annotations

import numpy as np


def _validate_target_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching 1D finite numeric arrays for evaluation."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays.")
    if yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("y_true and y_pred must contain only finite values.")
    return yt, yp


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Squared Error (MSE)."""
    yt, yp = _validate_target_pair(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error (MAE)."""
    yt, yp = _validate_target_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate the coefficient of determination (R^2)."""
    yt, yp = _validate_target_pair(y_true, y_pred)

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))

    if ss_tot <= 0.0:
        raise ValueError("R^2 is undefined when actual values are constant.")

    return float(1.0 - (ss_res / ss_tot))


def adjusted_r_squared(r2: float, n_samples: int, n_features: int) -> float:
    """Calculate adjusted R^2, excluding the intercept."""
    if n_features < 1:
        raise ValueError("n_features must be at least 1.")
    if n_samples <= n_features + 1:
        raise ValueError("Insufficient observations for adjusted R^2.")

    return float(
        1.0 - ((1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1))
    )


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Return all regression evaluation metrics."""
    yt, yp = _validate_target_pair(y_true, y_pred)
    r2 = r_squared(yt, yp)

    return {
        "MSE": mean_squared_error(yt, yp),
        "RMSE": root_mean_squared_error(yt, yp),
        "MAE": mean_absolute_error(yt, yp),
        "R2": r2,
        "Adjusted_R2": adjusted_r_squared(r2, len(yt), n_features),
    }


def residual_analysis(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute transparent NumPy residual diagnostics for regression errors."""
    yt, yp = _validate_target_pair(y_true, y_pred)
    residuals = yt - yp
    n = len(residuals)

    mean_res = float(np.mean(residuals))
    var_res = float(np.var(residuals, ddof=1)) if n > 1 else 0.0
    std_res = float(np.sqrt(var_res))

    if std_res > 1e-12:
        z_res = (residuals - mean_res) / std_res
        skewness = float(np.mean(z_res ** 3))
        excess_kurtosis = float(np.mean(z_res ** 4) - 3.0)
    else:
        skewness = 0.0
        excess_kurtosis = 0.0

    # Check linear correlation between predicted values and residuals
    pred_std = float(np.std(yp, ddof=1)) if n > 1 else 0.0
    if pred_std > 1e-12 and std_res > 1e-12:
        corr_pred_res = float(
            np.sum((yp - np.mean(yp)) * (residuals - mean_res))
            / ((n - 1) * pred_std * std_res)
        )
    else:
        corr_pred_res = 0.0

    q25, median_res, q75 = np.quantile(residuals, [0.25, 0.50, 0.75])
    return {
        "count": int(n),
        "mean": mean_res,
        "std": std_res,
        "variance": var_res,
        "min": float(np.min(residuals)),
        "q25": float(q25),
        "median": float(median_res),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "max": float(np.max(residuals)),
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "corr_predicted_vs_residual": corr_pred_res,
    }
