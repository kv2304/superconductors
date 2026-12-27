"""Baseline models."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class Ridge(RegressorMixin, BaseEstimator):
    """Least squares with a penalty on large weights."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        """Solve (XᵀX + αI) w = Xᵀy for the weights."""
        X, y = np.asarray(X), np.asarray(y)
        X_mean, y_mean = X.mean(axis=0), y.mean()
        X, y = X - X_mean, y - y_mean
        self.weights_ = np.linalg.solve(X.T @ X + self.alpha * np.eye(X.shape[1]), X.T @ y)
        self.intercept_ = y_mean - X_mean @ self.weights_
        return self

    def predict(self, X):
        """Return the weighted sum of the features."""
        return np.asarray(X) @ self.weights_ + self.intercept_


class NearestNeighbour(RegressorMixin, BaseEstimator):
    """Average of the k closest training materials."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        """Store the training materials."""
        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        return self

    def predict(self, X):
        """Return the mean of the k nearest, using |a − b|² = |a|² + |b|² − 2a·b."""
        X = np.asarray(X)
        distance = (X**2).sum(axis=1)[:, None] + (self.X_**2).sum(axis=1) - 2 * X @ self.X_.T
        nearest = np.argpartition(distance, self.k - 1, axis=1)[:, :self.k]
        return self.y_[nearest].mean(axis=1)
