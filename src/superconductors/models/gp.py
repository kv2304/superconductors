"""Gaussian process, which gives an uncertainty with each prediction."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin


def kernel(A, B, length):
    """Return the Matérn-3/2 similarity of every pair of materials."""
    d = np.sqrt(3) * cdist(A, B) / length
    return (1 + d) * np.exp(-d)


class GP(RegressorMixin, BaseEstimator):
    """Exact Gaussian process with noise given as a fraction of the signal variance."""

    def __init__(self, length=5.0, noise=0.1):
        self.length = length
        self.noise = noise

    def fit(self, X, y):
        """Solve (K + noise I) a = y with a Cholesky factorisation."""
        self.X_, y = np.asarray(X), np.asarray(y)
        self.mean_ = y.mean()
        K = kernel(self.X_, self.X_, self.length)
        K[np.diag_indices_from(K)] += self.noise
        self.factor_ = cho_factor(K, lower=True, overwrite_a=True)
        self.a_ = cho_solve(self.factor_, y - self.mean_)
        self.variance_ = (y - self.mean_) @ self.a_ / len(y)
        return self

    def predict(self, X, return_std=False):
        """Return the mean, and the standard deviation if asked."""
        k = kernel(np.asarray(X), self.X_, self.length)
        mean = k @ self.a_ + self.mean_
        if not return_std:
            return mean
        explained = np.einsum("ij,ji->i", k, cho_solve(self.factor_, k.T))
        return mean, np.sqrt(self.variance_ * (1 + self.noise - explained))
