"""Checks on the prediction intervals."""

import numpy as np
import pandas as pd

from superconductors.uncertainty.conformal import conformal, half_width


def sample(rng, n, noise=1.0):
    """Return predictions whose errors grow with the predicted Tc."""
    predicted = rng.uniform(5, 100, n)
    return pd.DataFrame({"predicted": predicted, "measured": predicted + noise * 0.05 * predicted * rng.normal(size=n)})


def test_half_width_by_hand():
    assert half_width(np.array([1, -2, 3, -4, 5, 6, 7, 8, 9]), 0.8) == 8
    assert half_width(np.array([1, 2]), 0.9) == np.inf


def test_intervals_cover_the_right_share():
    rng = np.random.default_rng(0)
    test = sample(rng, 20000)
    low, high = conformal(sample(rng, 5000), test["predicted"], 0.9)
    assert abs(test["measured"].between(low, high).mean() - 0.9) < 0.02


def test_coverage_falls_when_errors_grow():
    rng = np.random.default_rng(0)
    test = sample(rng, 5000, noise=3)
    low, high = conformal(sample(rng, 5000), test["predicted"], 0.9)
    assert test["measured"].between(low, high).mean() < 0.6
