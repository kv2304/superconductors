"""Checks the boosting and hurdle models on made-up data."""

import numpy as np
import pytest
from sklearn.metrics import r2_score

from superconductors.models.boosting import lightgbm, xgboost
from superconductors.models.hurdle import Hurdle

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 4))
y = 30 + 15 * np.sin(X[:, 0]) + 10 * X[:, 1] + rng.normal(size=600)
train, test = slice(0, 450), slice(450, None)


@pytest.mark.parametrize("model", [xgboost(), lightgbm(), Hurdle(cutoff=30)],
                         ids=["xgboost", "lightgbm", "hurdle"])
def test_learns_a_smooth_function(model):
    assert r2_score(y[test], model.fit(X[train], y[train]).predict(X[test])) > 0.85
