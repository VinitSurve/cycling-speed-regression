"""Multiple linear regression algorithms implemented using NumPy."""

import numpy as np


def _validate_inputs(X, y):
    """Validate the feature matrix and target vector."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows.")

    if X.shape[0] == 0:
        raise ValueError("Training data cannot be empty.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain only finite values.")

    return X, y


def predict(X, beta):
    """Generate predictions using the learned coefficients."""
    return X @ beta


def mean_squared_error(y_true, y_pred):
    """Calculate Mean Squared Error."""
    return np.mean((y_true - y_pred) ** 2)


def fit_normal_equation(X, y):
    """Fit regression using the Normal Equation."""
    X, y = _validate_inputs(X, y)

    beta = np.linalg.solve(
        X.T @ X,
        X.T @ y
    )

    return beta


def fit_batch_gradient_descent(
    X,
    y,
    learning_rate=0.05,
    epochs=1000
):
    """Fit regression using Batch Gradient Descent."""
    X, y = _validate_inputs(X, y)

    n_samples, n_features = X.shape
    beta = np.zeros(n_features)
    history = []

    for _ in range(epochs):
        predictions = predict(X, beta)
        errors = predictions - y

        gradients = (2 / n_samples) * (X.T @ errors)

        beta -= learning_rate * gradients

        history.append(
            mean_squared_error(y, predict(X, beta))
        )

    return beta, history


def fit_stochastic_gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=100,
    random_state=42
):
    """Fit regression using Stochastic Gradient Descent."""
    X, y = _validate_inputs(X, y)

    n_samples, n_features = X.shape
    beta = np.zeros(n_features)
    history = []

    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        indices = rng.permutation(n_samples)

        # Gradually reduce learning rate for stability.
        current_rate = learning_rate / np.sqrt(epoch + 1)

        for index in indices:
            prediction = X[index] @ beta
            error = prediction - y[index]

            gradient = 2 * X[index] * error

            beta -= current_rate * gradient

        history.append(
            mean_squared_error(y, predict(X, beta))
        )

    return beta, history


def fit_mini_batch_gradient_descent(
    X,
    y,
    learning_rate=0.05,
    epochs=300,
    batch_size=32,
    random_state=42
):
    """Fit regression using Mini-batch Gradient Descent."""
    X, y = _validate_inputs(X, y)

    n_samples, n_features = X.shape
    beta = np.zeros(n_features)
    history = []

    rng = np.random.default_rng(random_state)

    for _ in range(epochs):
        indices = rng.permutation(n_samples)

        for start in range(0, n_samples, batch_size):
            batch_indices = indices[start:start + batch_size]

            X_batch = X[batch_indices]
            y_batch = y[batch_indices]

            predictions = predict(X_batch, beta)
            errors = predictions - y_batch

            gradients = (
                2 / len(batch_indices)
            ) * (X_batch.T @ errors)

            beta -= learning_rate * gradients

        history.append(
            mean_squared_error(y, predict(X, beta))
        )

    return beta, history
