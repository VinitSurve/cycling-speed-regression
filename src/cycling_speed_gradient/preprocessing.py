"""Feature preprocessing utilities for cycling speed regression."""

import numpy as np


def fit_standardizer(X):
    """
    Calculate feature means and standard deviations from training data.

    Parameters
    ----------
    X : numpy.ndarray
        Training feature matrix with shape (n_samples, n_features).

    Returns
    -------
    tuple
        Feature means and standard deviations.
    """
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)

    if np.any(stds == 0):
        raise ValueError("Cannot standardize a constant feature.")

    return means, stds


def transform_features(X, means, stds):
    """
    Standardize features using previously calculated statistics.
    """
    return (X - means) / stds


def add_intercept(X):
    """
    Add a column of ones for the regression intercept.
    """
    return np.column_stack((np.ones(X.shape[0]), X))
