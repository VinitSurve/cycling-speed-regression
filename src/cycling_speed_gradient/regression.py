"""Multiple linear regression algorithms implemented using NumPy."""

from __future__ import annotations

import numpy as np

from cycling_speed_gradient.evaluation import mean_squared_error


def _validate_inputs(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate the feature matrix and target vector."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if X_arr.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D.")

    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y must have the same number of rows.")

    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("Training data cannot be empty.")

    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("X and y must contain only finite values.")

    return X_arr, y_arr


def _validate_gd_hyperparameters(
    learning_rate: float,
    epochs: int,
    batch_size: int | None = None,
) -> None:
    """Validate positive finite hyperparameters for gradient descent solvers."""
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite float.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be at least 1.")


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Generate predictions using the learned coefficients."""
    X_arr = np.asarray(X, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)

    if X_arr.ndim != 2 or beta_arr.ndim != 1:
        raise ValueError("X must be 2D and beta must be 1D.")
    if X_arr.shape[1] != beta_arr.shape[0]:
        raise ValueError("Number of columns in X must match length of beta.")
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(beta_arr)):
        raise ValueError("X and beta must contain only finite values.")

    return X_arr @ beta_arr


def fit_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit regression using the Normal Equation (X^T X) beta = X^T y."""
    X_arr, y_arr = _validate_inputs(X, y)
    gram = X_arr.T @ X_arr
    rhs = X_arr.T @ y_arr
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Normal Equation matrix X.T @ X is singular; use fit_svd_pseudoinverse instead."
        ) from exc

    if not np.all(np.isfinite(beta)):
        raise FloatingPointError("Normal Equation produced non-finite coefficients.")
    return beta


def moore_penrose_pseudoinverse(
    X: np.ndarray,
    rcond: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Moore-Penrose pseudoinverse X^+ = V Sigma^+ U^T via thin SVD.

    Returns (X_pinv, U, singular_values, Vt).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")

    u, s, vt = np.linalg.svd(X_arr, full_matrices=False)
    cutoff = rcond * np.max(s) if s.size > 0 else 0.0
    s_inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    x_pinv = (vt.T * s_inv) @ u.T
    return x_pinv, u, s, vt


def fit_svd_pseudoinverse(
    X: np.ndarray,
    y: np.ndarray,
    rcond: float = 1e-12,
) -> np.ndarray:
    """Fit regression coefficients via SVD Moore-Penrose pseudoinverse beta = X^+ y."""
    X_arr, y_arr = _validate_inputs(X, y)
    x_pinv, _, _, _ = moore_penrose_pseudoinverse(X_arr, rcond=rcond)
    beta = x_pinv @ y_arr
    if not np.all(np.isfinite(beta)):
        raise FloatingPointError("SVD solver produced non-finite coefficients.")
    return beta


def fit_batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    epochs: int = 1000,
) -> tuple[np.ndarray, list[float]]:
    """Fit regression using Batch Gradient Descent."""
    X_arr, y_arr = _validate_inputs(X, y)
    _validate_gd_hyperparameters(learning_rate=learning_rate, epochs=epochs)

    n_samples, n_features = X_arr.shape
    beta = np.zeros(n_features, dtype=np.float64)
    history: list[float] = []

    for epoch in range(epochs):
        predictions = predict(X_arr, beta)
        errors = predictions - y_arr
        gradients = (2.0 / n_samples) * (X_arr.T @ errors)

        beta = beta - learning_rate * gradients
        if not np.all(np.isfinite(beta)):
            raise FloatingPointError(
                f"Batch GD diverged at epoch {epoch + 1}; reduce learning_rate."
            )

        history.append(mean_squared_error(y_arr, predict(X_arr, beta)))

    return beta, history


def fit_stochastic_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    epochs: int = 100,
    random_state: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Fit regression using Stochastic Gradient Descent with inverse-sqrt decay."""
    X_arr, y_arr = _validate_inputs(X, y)
    _validate_gd_hyperparameters(learning_rate=learning_rate, epochs=epochs)

    n_samples, n_features = X_arr.shape
    beta = np.zeros(n_features, dtype=np.float64)
    history: list[float] = []
    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        indices = rng.permutation(n_samples)
        current_rate = learning_rate / np.sqrt(epoch + 1)

        for index in indices:
            prediction = float(X_arr[index] @ beta)
            error = prediction - y_arr[index]
            gradient = 2.0 * X_arr[index] * error
            beta = beta - current_rate * gradient
            if not np.all(np.isfinite(beta)):
                raise FloatingPointError(
                    f"SGD diverged at epoch {epoch + 1}; reduce learning_rate."
                )

        history.append(mean_squared_error(y_arr, predict(X_arr, beta)))

    return beta, history


def fit_mini_batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    epochs: int = 300,
    batch_size: int = 32,
    random_state: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Fit regression using Mini-batch Gradient Descent."""
    X_arr, y_arr = _validate_inputs(X, y)
    _validate_gd_hyperparameters(
        learning_rate=learning_rate, epochs=epochs, batch_size=batch_size
    )

    n_samples, n_features = X_arr.shape
    beta = np.zeros(n_features, dtype=np.float64)
    history: list[float] = []
    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        indices = rng.permutation(n_samples)

        for start in range(0, n_samples, batch_size):
            batch_indices = indices[start : start + batch_size]
            X_batch = X_arr[batch_indices]
            y_batch = y_arr[batch_indices]

            predictions = predict(X_batch, beta)
            errors = predictions - y_batch
            gradients = (2.0 / len(batch_indices)) * (X_batch.T @ errors)

            beta = beta - learning_rate * gradients
            if not np.all(np.isfinite(beta)):
                raise FloatingPointError(
                    f"Mini-batch GD diverged at epoch {epoch + 1}; reduce learning_rate."
                )

        history.append(mean_squared_error(y_arr, predict(X_arr, beta)))

    return beta, history
