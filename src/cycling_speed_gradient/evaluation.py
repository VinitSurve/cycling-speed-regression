"""Evaluation metrics for regression models."""

import numpy as np


def mean_squared_error(y_true, y_pred):
    """Calculate Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    """Calculate Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true, y_pred):
    """Calculate Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(np.abs(y_true - y_pred))


def r_squared(y_true, y_pred):
    """Calculate the coefficient of determination."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        raise ValueError("R² is undefined when actual values are constant.")

    return 1 - (ss_res / ss_tot)


def adjusted_r_squared(r2, n_samples, n_features):
    """Calculate adjusted R², excluding the intercept."""
    if n_samples <= n_features + 1:
        raise ValueError("Insufficient observations for adjusted R².")

    return 1 - (
        (1 - r2) * (n_samples - 1)
        / (n_samples - n_features - 1)
    )


def regression_metrics(y_true, y_pred, n_features):
    """Return all regression evaluation metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r2 = r_squared(y_true, y_pred)

    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2,
        "Adjusted_R2": adjusted_r_squared(
            r2,
            len(y_true),
            n_features
        ),
    }
