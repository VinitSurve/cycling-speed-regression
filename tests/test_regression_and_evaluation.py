"""Unit tests for preprocessing, optimization solvers, stability, and evaluation."""

import numpy as np
import pandas as pd
import pytest

from cycling_speed_gradient.evaluation import (
    adjusted_r_squared,
    mean_absolute_error,
    mean_squared_error,
    r_squared,
    regression_metrics,
    residual_analysis,
    root_mean_squared_error,
)
from cycling_speed_gradient.preprocessing import (
    add_intercept,
    build_feature_matrix_and_target,
    fit_standardizer,
    transform_features,
    unstandardize_coefficients,
)
from cycling_speed_gradient.regression import (
    fit_batch_gradient_descent,
    fit_mini_batch_gradient_descent,
    fit_normal_equation,
    fit_stochastic_gradient_descent,
    fit_svd_pseudoinverse,
    moore_penrose_pseudoinverse,
    predict,
)


def test_preprocessing_standardization_and_unstandardize_roundtrip() -> None:
    df = pd.DataFrame(
        {
            "road_gradient": [0.0, 2.0, -2.0, 4.0],
            "rider_weight": [60.0, 70.0, 80.0, 90.0],
            "average_speed": [30.0, 25.0, 35.0, 20.0],
        }
    )
    X_raw, y = build_feature_matrix_and_target(df, ["road_gradient", "rider_weight"], "average_speed")
    means, stds = fit_standardizer(X_raw)
    X_scaled = transform_features(X_raw, means, stds)

    np.testing.assert_allclose(np.mean(X_scaled, axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(X_scaled, axis=0), 1.0, atol=1e-12)

    X_design = add_intercept(X_scaled)
    beta_scaled = fit_normal_equation(X_design, y)
    intercept, slopes = unstandardize_coefficients(beta_scaled, means, stds)
    preds_raw = intercept + X_raw @ slopes
    np.testing.assert_allclose(preds_raw, predict(X_design, beta_scaled), atol=1e-10)


def test_preprocessing_rejects_constant_and_non_finite_inputs() -> None:
    with pytest.raises(ValueError, match="constant"):
        fit_standardizer(np.array([[1.0, 5.0], [2.0, 5.0]]))

    with pytest.raises(ValueError, match="finite"):
        fit_standardizer(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_all_regression_solvers_recover_linear_truth_and_reproduce() -> None:
    rng = np.random.default_rng(101)
    n = 400
    X_raw = np.column_stack((rng.normal(0.0, 2.0, n), rng.normal(72.0, 9.0, n)))
    means, stds = fit_standardizer(X_raw)
    X = add_intercept(transform_features(X_raw, means, stds))
    y = 30.0 - 2.8 * X_raw[:, 0] + 0.05 * (X_raw[:, 1] - 72.0)

    beta_ne = fit_normal_equation(X, y)
    beta_svd = fit_svd_pseudoinverse(X, y)
    beta_bgd, hist_bgd = fit_batch_gradient_descent(X, y, learning_rate=0.08, epochs=600)
    beta_sgd, hist_sgd = fit_stochastic_gradient_descent(
        X, y, learning_rate=0.05, epochs=80, random_state=42
    )
    beta_mbgd, hist_mbgd = fit_mini_batch_gradient_descent(
        X, y, learning_rate=0.05, epochs=250, batch_size=32, random_state=42
    )

    np.testing.assert_allclose(beta_ne, beta_svd, atol=1e-11)
    np.testing.assert_allclose(beta_ne, beta_bgd, atol=1e-6)
    np.testing.assert_allclose(beta_ne, beta_sgd, atol=1e-2)
    np.testing.assert_allclose(beta_ne, beta_mbgd, atol=1e-4)

    assert hist_bgd[-1] < hist_bgd[0]
    assert hist_sgd[-1] < hist_sgd[0]
    assert hist_mbgd[-1] < hist_mbgd[0]

    # Exact reproducibility check for stochastic solvers
    beta_sgd_2, hist_sgd_2 = fit_stochastic_gradient_descent(
        X, y, learning_rate=0.05, epochs=80, random_state=42
    )
    np.testing.assert_array_equal(beta_sgd, beta_sgd_2)
    assert hist_sgd == hist_sgd_2


def test_numerical_stability_collinear_matrix_and_divergence_guard() -> None:
    # Exact collinear column: x2 = 2 * x1
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    X_collinear = np.column_stack((np.ones(5), x1, 2.0 * x1))
    y = 2.0 + 3.0 * x1

    with pytest.raises(ValueError, match="singular"):
        fit_normal_equation(X_collinear, y)

    beta_svd = fit_svd_pseudoinverse(X_collinear, y)
    x_pinv, _, _, _ = moore_penrose_pseudoinverse(X_collinear)
    assert x_pinv.shape == (3, 5)
    np.testing.assert_allclose(predict(X_collinear, beta_svd), y, atol=1e-11)

    # Excessively large learning rate must raise FloatingPointError rather than silent NaNs
    X_ok = np.column_stack((np.ones(10), np.arange(10, dtype=float)))
    y_ok = np.arange(10, dtype=float)
    with pytest.raises(FloatingPointError, match="diverged"):
        fit_batch_gradient_descent(X_ok, y_ok, learning_rate=10.0, epochs=200)


def test_evaluation_metrics_and_residual_diagnostics() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])

    assert mean_squared_error(y_true, y_pred) == pytest.approx(6.5)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(6.5))
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(2.5)
    r2 = r_squared(y_true, y_pred)
    assert r2 == pytest.approx(1.0 - (26.0 / 500.0))
    assert adjusted_r_squared(r2, 4, 1) == pytest.approx(1.0 - (1.0 - r2) * 3.0 / 2.0)

    metrics = regression_metrics(y_true, y_pred, n_features=1)
    assert set(metrics.keys()) == {"MSE", "RMSE", "MAE", "R2", "Adjusted_R2"}

    res = residual_analysis(y_true, y_pred)
    assert res["count"] == 4
    assert res["mean"] == pytest.approx(0.0)
    assert res["min"] == pytest.approx(-3.0)
    assert res["max"] == pytest.approx(3.0)

    with pytest.raises(ValueError, match="constant"):
        r_squared(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0]))
