"""Checks that the outer test fold never reaches training or tuning."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from superconductors.validation.class_out import main_elements
from superconductors.validation.nested import SPLITS, grid_search, nested

METALS = ["Nb", "V", "Ta", "Ti", "Zr", "Mo", "Re", "W", "Hf", "Ru"]
formulas = [f"{rare}1Ba2Cu3O{x}" for rare in ["Y", "Nd", "Sm", "Eu", "Gd", "Dy", "Ho", "Er"] for x in (6.8, 7)]
formulas += [f"{rare}1Fe1As{x}O1" for rare in ["La", "Ce", "Pr", "Nd", "Sm", "Gd"] for x in (1, 1.1)]
formulas += [f"{a}{x}{b}1" for a, b in zip(METALS, METALS[1:]) for x in (1, 2, 3)]
table = pd.DataFrame({"formula": formulas, "critical_temp": np.arange(len(formulas), dtype=float)})
table["x"] = np.arange(len(table))
groups = table["formula"].map(main_elements).to_numpy()
fits = []


class Recorder(RegressorMixin, BaseEstimator):
    """Records the rows it is trained and tested on."""

    def __init__(self, setting=0):
        self.setting = setting

    def fit(self, X, y):
        self.rows_ = X["x"].to_numpy()
        self.mean_ = np.mean(y)
        return self

    def predict(self, X):
        fits.append((self.rows_, X["x"].to_numpy()))
        return np.full(len(X), self.mean_ + self.setting)


@pytest.mark.parametrize("name", SPLITS)
def test_settings_never_see_outer_test(name):
    fits.clear()
    outer, inner = SPLITS[name]
    predictions, settings = nested(grid_search(Recorder(), {"setting": [0, 1]}), table, ["x"], outer, inner)
    folds = list(outer(table))
    assert len(settings) == len(folds)
    calls = len(fits) // len(folds)
    assert calls == 2 * 5 + 1
    for i, (_, test) in enumerate(folds):
        *tuning, final = fits[i * calls:(i + 1) * calls]
        assert set(final[1]) == set(test)
        assert not set(final[0]) & set(test)
        for train_rows, inner_rows in tuning:
            assert not (set(train_rows) | set(inner_rows)) & set(test)
            if name != "random":
                assert not set(groups[train_rows]) & set(groups[inner_rows])
    assert np.array_equal(predictions["measured"], table["critical_temp"].iloc[predictions["row"]])
