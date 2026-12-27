"""Checks the Optuna search on made-up data."""

import numpy as np
import optuna
import pandas as pd
import pytest

from superconductors.models.registry import MODELS
from superconductors.models.tune import SPACES, OptunaSearch

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))
y = pd.Series(30 + 10 * X["a"])
cv = [(np.arange(60), np.arange(60, 120)), (np.arange(60, 120), np.arange(60))]


@pytest.mark.parametrize("name", SPACES)
def test_every_space_fits_its_model(name):
    trial = optuna.trial.FixedTrial(SPACES[name](optuna.create_study().ask()))
    OptunaSearch(MODELS[name][0], SPACES[name], cv).with_settings(SPACES[name](trial))


def test_search_resumes_from_saved_trials(tmp_path):
    storage = f"sqlite:///{tmp_path / 'trials.db'}"
    for trials in (2, 3, 3):
        search = OptunaSearch(MODELS["xgboost"][0], SPACES["xgboost"], cv, trials, storage, "test").fit(X, y)
    assert len(optuna.load_study(study_name="test", storage=storage).trials) == 3
    assert search.best_score_ < 0 and len(search.predict(X)) == len(X)
