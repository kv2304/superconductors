"""Checks on the feature sets and the refits with new seeds."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from superconductors.analysis.ablation import PHYSICS, average_seeds, feature_sets, refit
from superconductors.models.registry import MODELS
from superconductors.validation.nested import grid_search, nested

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 3))
table = pd.DataFrame(X, columns=["a", "b", "c"])
table["critical_temp"] = 50 + 10 * X[:, 0] + rng.normal(size=60)
table["formula"] = "Nb"


def test_sets_split_the_features():
    sets = feature_sets(["mean_atomic_mass", *PHYSICS])
    assert sets["generic"] == ["mean_atomic_mass"]
    assert sets["all"] == sets["generic"] + sets["physics"]


@pytest.mark.parametrize("name", ["ridge", "xgboost"])
def test_seed_zero_repeats_nested(name):
    columns, folds = ["a", "b", "c"], list(KFold(3).split(table))
    model, grid = MODELS[name]
    first, settings = nested(grid_search(model, grid), table, columns, lambda _: folds, KFold(3).split)
    assert np.allclose(refit(model, settings, table, columns, folds, 0)["predicted"], first["predicted"])
    if name == "xgboost":
        assert not np.allclose(refit(model, settings, table, columns, folds, 1)["predicted"], first["predicted"])


def test_average_seeds():
    draws = np.tile([[1.0], [3.0]], 4000)
    average = average_seeds(draws, rng)
    assert set(average) == {1, 2, 3}
    assert abs(average.mean() - 2) < 0.05
