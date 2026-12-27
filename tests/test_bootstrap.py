"""Checks on the resampled scores."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from superconductors.analysis.bootstrap import bootstrap, interval

rng = np.random.default_rng(0)


def test_scores_match_sklearn_on_a_resample():
    measured = rng.uniform(0, 100, 6)
    predictions = pd.DataFrame({"measured": measured, "predicted": measured + rng.normal(0, 5, 6)})
    draws = bootstrap(predictions, list("aabbcc"), draws=1, seed=3)
    counts = np.random.default_rng(3).multinomial(3, np.full(3, 1 / 3))
    rows = predictions.iloc[[i for g, n in enumerate(counts) for i in [2 * g, 2 * g + 1] * n]]
    for name, score in [("mae_K", mean_absolute_error), ("rmse_K", root_mean_squared_error), ("r2", r2_score)]:
        assert np.isclose(draws[name][0], score(rows["measured"], rows["predicted"]))


def test_copies_in_a_group_add_no_certainty():
    measured = rng.uniform(0, 100, 50)
    one = pd.DataFrame({"measured": measured, "predicted": measured + rng.normal(0, 5, 50)})
    many = pd.concat([one] * 10)
    groups = np.arange(50)
    assert np.allclose(interval(bootstrap(one, groups)["mae_K"]), interval(bootstrap(many, np.tile(groups, 10))["mae_K"]))
