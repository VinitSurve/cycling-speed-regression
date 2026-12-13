"""Unit tests for pure-NumPy mathematical foundations and diagnostics."""

import numpy as np
import pytest

from cycling_speed_gradient.math_foundations import (
    analyze_design_matrix,
    compute_bivariate_summary,
    compute_correlation,
    compute_correlation_matrix,
    compute_covariance,
    compute_covariance_matrix,
    compute_mean,
    compute_std,
    compute_variance,
    information_gain,
    monte_carlo_coefficient_simulation,
    shannon_entropy,
    svd_diagnostics,
)


def test_descriptive_and_bivariate_statistics_match_numpy() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.1, 5.9, 8.2, 9.8])

    assert compute_mean(x) == pytest.approx(float(np.mean(x)))
    assert compute_variance(x, ddof=1) == pytest.approx(float(np.var(x, ddof=1)))
    assert compute_std(x, ddof=1) == pytest.approx(float(np.std(x, ddof=1)))
    assert compute_covariance(x, y, ddof=1) == pytest.approx(float(np.cov(x, y, ddof=1)[0, 1]))
    assert compute_correlation(x, y) == pytest.approx(float(np.corrcoef(x, y)[0, 1]))

    mat = np.column_stack((x, y))
    np.testing.assert_allclose(compute_covariance_matrix(mat), np.cov(mat, rowvar=False, ddof=1))
    np.testing.assert_allclose(compute_correlation_matrix(mat), np.corrcoef(mat, rowvar=False))


def test_matrix_algebra_and_svd_diagnostics() -> None:
    rng = np.random.default_rng(7)
    x1 = rng.normal(0.0, 1.0, size=60)
    x2 = rng.normal(0.0, 1.0, size=60)
    X = np.column_stack((np.ones(60), x1, x2))
    y = 3.0 - 2.5 * x1 + 0.5 * x2

    alg = analyze_design_matrix(X)
    assert alg["shape"] == [60, 3]
    assert alg["transpose_shape"] == [3, 60]
    assert alg["gram_shape"] == [3, 3]
    assert alg["rank"] == 3
    assert alg["is_full_column_rank"] is True
    assert alg["gram_determinant"] > 0.0
    assert alg["condition_number"] < 10.0

    svd = svd_diagnostics(X, y)
    assert svd["max_reconstruction_error"] < 1e-12
    assert svd["max_abs_coef_diff_vs_normal_eq"] < 1e-12
    np.testing.assert_allclose(svd["svd_coefficients"], [3.0, -2.5, 0.5], atol=1e-12)


def test_monte_carlo_coefficient_simulation_reproducible() -> None:
    rng = np.random.default_rng(11)
    x1 = rng.normal(0.0, 2.0, size=120)
    x2 = rng.normal(70.0, 8.0, size=120)
    X = np.column_stack((np.ones(120), x1, x2))
    y = 30.0 - 2.5 * x1 + 0.02 * x2 + rng.normal(0.0, 2.0, size=120)

    sim1 = monte_carlo_coefficient_simulation(X, y, n_simulations=200, seed=99)
    sim2 = monte_carlo_coefficient_simulation(X, y, n_simulations=200, seed=99)
    assert sim1 == sim2
    assert len(sim1["beta_mean"]) == 3
    assert all(lo < m < hi for lo, m, hi in zip(sim1["beta_ci95_lower"], sim1["beta_mean"], sim1["beta_ci95_upper"]))


def test_entropy_and_information_gain() -> None:
    # Uniform 2-class labels -> exact 1 bit entropy
    assert shannon_entropy(np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    # Deterministic relationship yields strictly higher IG than independent noise
    rng = np.random.default_rng(5)
    signal = np.linspace(-5.0, 5.0, 200)
    noise = rng.normal(0.0, 1.0, size=200)
    target = 30.0 - 3.0 * signal

    ig_signal = information_gain(signal, target, n_feature_bins=5, n_target_bins=5)
    ig_noise = information_gain(noise, target, n_feature_bins=5, n_target_bins=5)
    assert ig_signal["information_gain_bits"] > ig_noise["information_gain_bits"]
    assert 0.0 <= ig_signal["normalized_information_gain"] <= 1.0

    summary = compute_bivariate_summary(np.column_stack((signal, noise)), target, ["sig", "noise"], "target")
    assert set(summary["information_gain_on_target"].keys()) == {"sig", "noise"}
