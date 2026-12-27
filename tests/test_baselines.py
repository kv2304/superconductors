"""Checks the baseline models against known answers."""

import numpy as np
import pytest
from sklearn import linear_model
from sklearn.neighbors import KNeighborsRegressor

from superconductors.models.baselines import NearestNeighbour, Ridge

rng = np.random.default_rng(0)
X = rng.normal(2, 1, (200, 5))
y = X @ [1, -2, 0, 3, 0.5] + 10 + rng.normal(size=200)


@pytest.mark.parametrize("alpha", [0.001, 1, 1000])
def test_ridge_matches_scikit_learn(alpha):
    expected = linear_model.Ridge(alpha=alpha).fit(X, y)
    model = Ridge(alpha).fit(X, y)
    assert np.allclose(model.weights_, expected.coef_)
    assert np.allclose(model.predict(X), expected.predict(X))


def test_ridge_matches_formula():
    x, t = X[:, 0] - X[:, 0].mean(), y - y.mean()
    assert np.isclose(Ridge(3).fit(X[:, :1], y).weights_[0], x @ t / (x @ x + 3))


@pytest.mark.parametrize("k", [1, 7, 200])
def test_nearest_neighbour_matches_scikit_learn(k):
    new = rng.normal(2, 1, (50, 5))
    expected = KNeighborsRegressor(k).fit(X, y).predict(new)
    assert np.allclose(NearestNeighbour(k).fit(X, y).predict(new), expected)
