"""Checks on the coverage at every confidence level."""

import numpy as np
import pandas as pd

from superconductors.uncertainty.calibration import curve, limits

rng = np.random.default_rng(0)
LEVELS = [0.2, 0.5, 0.8]


def sample(n, noise=1.0):
    """Return predictions with random errors in five folds."""
    predicted = rng.uniform(50, 100, n)
    return pd.DataFrame({"fold": np.arange(n) % 5, "predicted": predicted,
                         "measured": predicted + noise * rng.normal(size=n)})


def test_curve_follows_the_level():
    assert np.allclose(curve(sample(20000), None, LEVELS), LEVELS, atol=0.03)


def test_curve_falls_below_the_level_under_shift():
    assert (np.array(curve(sample(5000, noise=5), sample(5000), LEVELS)) < np.array(LEVELS) / 2).all()


def test_a_fold_never_sets_its_own_width():
    predictions = sample(1000)
    first = predictions["fold"] == 0
    changed = predictions.assign(measured=predictions["measured"] + 1000 * first)
    for before, after in zip(limits(predictions), limits(changed)):
        assert np.array_equal(before[first], after[first])
