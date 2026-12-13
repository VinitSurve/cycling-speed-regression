"""Transparent NumPy mathematical foundations for linear regression analysis."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from cycling_speed_gradient.regression import (
    fit_normal_equation,
    fit_svd_pseudoinverse,
    moore_penrose_pseudoinverse,
    predict,
)


def _validate_vector(values: np.ndarray, name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def compute_mean(values: np.ndarray) -> float:
    """Compute arithmetic mean from scratch using NumPy sum and length."""
    arr = _validate_vector(values)
    return float(np.sum(arr) / arr.size)


def compute_variance(values: np.ndarray, ddof: int = 1) -> float:
    """Compute variance with configurable degrees of freedom."""
    arr = _validate_vector(values)
    if arr.size <= ddof:
        raise ValueError("Sample size must exceed ddof to compute variance.")
    mean_val = compute_mean(arr)
    return float(np.sum((arr - mean_val) ** 2) / (arr.size - ddof))


def compute_std(values: np.ndarray, ddof: int = 1) -> float:
    """Compute standard deviation as the square root of variance."""
    return float(np.sqrt(compute_variance(values, ddof=ddof)))


def compute_covariance(x: np.ndarray, y: np.ndarray, ddof: int = 1) -> float:
    """Compute sample covariance between two equal-length vectors."""
    x_arr = _validate_vector(x, "x")
    y_arr = _validate_vector(y, "y")
    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have identical lengths.")
    if x_arr.size <= ddof:
        raise ValueError("Sample size must exceed ddof to compute covariance.")
    mx = compute_mean(x_arr)
    my = compute_mean(y_arr)
    return float(np.sum((x_arr - mx) * (y_arr - my)) / (x_arr.size - ddof))


def compute_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient from covariance and standard deviations."""
    cov = compute_covariance(x, y, ddof=1)
    sx = compute_std(x, ddof=1)
    sy = compute_std(y, ddof=1)
    if sx <= 1e-12 or sy <= 1e-12:
        raise ValueError("Correlation is undefined for a constant vector.")
    return float(cov / (sx * sy))


def compute_covariance_matrix(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Compute feature covariance matrix (1 / (n - ddof)) * X_centered^T @ X_centered."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] <= ddof or X_arr.shape[1] == 0:
        raise ValueError("X must be a 2D array with rows > ddof.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")

    centered = X_arr - np.mean(X_arr, axis=0)
    return (centered.T @ centered) / (X_arr.shape[0] - ddof)


def compute_correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation matrix from the sample covariance matrix."""
    cov_mat = compute_covariance_matrix(X, ddof=1)
    stds = np.sqrt(np.diag(cov_mat))
    if np.any(stds <= 1e-12):
        raise ValueError("Correlation matrix is undefined for constant columns.")
    denom = np.outer(stds, stds)
    return cov_mat / denom


def analyze_design_matrix(X: np.ndarray) -> dict[str, Any]:
    """Compute matrix algebra properties: transpose, Gram matrix, rank, det, condition."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")

    x_t = X_arr.T
    gram = x_t @ X_arr
    rank = int(np.linalg.matrix_rank(X_arr))
    gram_det = float(np.linalg.det(gram))
    cond = float(np.linalg.cond(X_arr))
    singular_values = np.linalg.svd(X_arr, compute_uv=False)

    return {
        "shape": [int(X_arr.shape[0]), int(X_arr.shape[1])],
        "transpose_shape": [int(x_t.shape[0]), int(x_t.shape[1])],
        "gram_shape": [int(gram.shape[0]), int(gram.shape[1])],
        "rank": rank,
        "is_full_column_rank": bool(rank == X_arr.shape[1]),
        "gram_determinant": gram_det,
        "condition_number": cond,
        "singular_values": [float(v) for v in singular_values],
    }


def svd_diagnostics(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Verify SVD reconstruction, Moore-Penrose pseudoinverse, and Normal Equation agreement."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = _validate_vector(y, "y")
    x_pinv, u, s, vt = moore_penrose_pseudoinverse(X_arr)
    reconstructed = (u * s) @ vt
    recon_error = float(np.max(np.abs(X_arr - reconstructed)))

    beta_svd = fit_svd_pseudoinverse(X_arr, y_arr)
    beta_ne = fit_normal_equation(X_arr, y_arr)
    coef_diff = float(np.max(np.abs(beta_svd - beta_ne)))

    return {
        "singular_values": [float(v) for v in s],
        "pseudoinverse_shape": [int(x_pinv.shape[0]), int(x_pinv.shape[1])],
        "max_reconstruction_error": recon_error,
        "svd_coefficients": [float(v) for v in beta_svd],
        "normal_equation_coefficients": [float(v) for v in beta_ne],
        "max_abs_coef_diff_vs_normal_eq": coef_diff,
    }


def monte_carlo_coefficient_simulation(
    X: np.ndarray,
    y: np.ndarray,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Estimate OLS coefficient sampling uncertainty via parametric Monte Carlo residual resampling.

    At each trial, draws a residual vector of size n with replacement from the empirical
    OLS residuals, constructs y_sim = X @ beta_hat + eps_sim, and refits beta_sim.
    """
    if n_simulations < 10:
        raise ValueError("n_simulations must be at least 10.")
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = _validate_vector(y, "y")

    beta_hat = fit_svd_pseudoinverse(X_arr, y_arr)
    y_hat = predict(X_arr, beta_hat)
    residuals = y_arr - y_hat

    rng = np.random.default_rng(seed)
    n_samples, n_params = X_arr.shape
    x_pinv, _, _, _ = moore_penrose_pseudoinverse(X_arr)
    betas = np.empty((n_simulations, n_params), dtype=np.float64)

    for trial in range(n_simulations):
        sampled_noise = rng.choice(residuals, size=n_samples, replace=True)
        y_sim = y_hat + sampled_noise
        betas[trial] = x_pinv @ y_sim

    return {
        "n_simulations": int(n_simulations),
        "seed": int(seed),
        "beta_mean": [float(v) for v in np.mean(betas, axis=0)],
        "beta_std": [float(v) for v in np.std(betas, axis=0, ddof=1)],
        "beta_ci95_lower": [float(v) for v in np.quantile(betas, 0.025, axis=0)],
        "beta_ci95_upper": [float(v) for v in np.quantile(betas, 0.975, axis=0)],
    }


def shannon_entropy(labels: np.ndarray) -> float:
    """Calculate Shannon entropy H(Y) in bits using pure NumPy."""
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("labels must be a non-empty 1D array.")
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / arr.size
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


def discretize_quantile_bins(values: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Discretize continuous 1D values into integer quantile bins."""
    arr = _validate_vector(values)
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(arr, quantiles))
    if edges.size < 2:
        return np.zeros(arr.size, dtype=np.int64)
    # Interior edges only so min/max stay inside extreme bins
    return np.digitize(arr, edges[1:-1], right=False)


def information_gain(
    feature: np.ndarray,
    target: np.ndarray,
    n_feature_bins: int = 5,
    n_target_bins: int = 5,
) -> dict[str, float]:
    """
    Compute Shannon entropy H(Y), conditional entropy H(Y|X), and Information Gain IG(Y; X)
    by discretizing continuous feature and target arrays into quantile bins.
    """
    feat_arr = _validate_vector(feature, "feature")
    targ_arr = _validate_vector(target, "target")
    if feat_arr.size != targ_arr.size:
        raise ValueError("feature and target must have equal length.")

    x_bins = discretize_quantile_bins(feat_arr, n_bins=n_feature_bins)
    y_bins = discretize_quantile_bins(targ_arr, n_bins=n_target_bins)

    h_y = shannon_entropy(y_bins)
    h_y_given_x = 0.0
    n_total = y_bins.size

    for bin_val in np.unique(x_bins):
        mask = x_bins == bin_val
        p_x = float(np.sum(mask) / n_total)
        h_y_given_x += p_x * shannon_entropy(y_bins[mask])

    ig = max(0.0, h_y - h_y_given_x)
    normalized_ig = (ig / h_y) if h_y > 1e-12 else 0.0
    return {
        "target_entropy_bits": float(h_y),
        "conditional_entropy_bits": float(h_y_given_x),
        "information_gain_bits": float(ig),
        "normalized_information_gain": float(normalized_ig),
    }


def compute_bivariate_summary(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    target_name: str,
) -> dict[str, Any]:
    """Compute descriptive stats, covariance matrix, correlation matrix, and IG."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = _validate_vector(y, target_name)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[1] != len(feature_names):
        raise ValueError("Feature matrix shape mismatch with target or feature_names.")

    combined = np.column_stack((X_arr, y_arr))
    names = [*feature_names, target_name]

    stats_by_col = {}
    for idx, col_name in enumerate(names):
        col_vals = combined[:, idx]
        stats_by_col[col_name] = {
            "mean": compute_mean(col_vals),
            "variance": compute_variance(col_vals, ddof=1),
            "std": compute_std(col_vals, ddof=1),
            "min": float(np.min(col_vals)),
            "max": float(np.max(col_vals)),
        }

    cov_mat = compute_covariance_matrix(combined, ddof=1)
    corr_mat = compute_correlation_matrix(combined)
    ig_by_feature = {
        fname: information_gain(X_arr[:, idx], y_arr)
        for idx, fname in enumerate(feature_names)
    }

    return {
        "columns": names,
        "summary_stats": stats_by_col,
        "covariance_matrix": cov_mat.tolist(),
        "correlation_matrix": corr_mat.tolist(),
        "information_gain_on_target": ig_by_feature,
    }
