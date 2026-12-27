"""Checks the hurdle, neural network and Gaussian process on made-up data."""

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import r2_score

from superconductors.models.boosting import lightgbm, xgboost
from superconductors.models.gp import GP
from superconductors.models.hurdle import Hurdle
from superconductors.models.mlp import MLP

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 4))
y = 30 + 15 * np.sin(X[:, 0]) + 10 * X[:, 1] + rng.normal(size=600)
train, test = slice(0, 450), slice(450, None)


@pytest.mark.parametrize("model", [xgboost(), lightgbm(), Hurdle(cutoff=30), MLP(), GP(length=3)],
                         ids=["xgboost", "lightgbm", "hurdle", "mlp", "gp"])
def test_learns_a_smooth_function(model):
    assert r2_score(y[test], model.fit(X[train], y[train]).predict(X[test])) > 0.85


def test_mlp_repeats_with_the_same_seed():
    first, second = (MLP(epochs=3).fit(X, y).predict(X) for _ in range(2))
    assert np.allclose(first, second)


def test_gp_matches_scikit_learn():
    expected = GaussianProcessRegressor(Matern(3, nu=1.5) + WhiteKernel(0.1), optimizer=None)
    expected.fit(X[train], y[train] - y[train].mean())
    model = GP(length=3, noise=0.1).fit(X[train], y[train])
    mean, std = model.predict(X[test], return_std=True)
    expected_mean, expected_std = expected.predict(X[test], return_std=True)
    assert np.allclose(mean, expected_mean + y[train].mean())
    assert np.allclose(std, np.sqrt(model.variance_) * expected_std)
