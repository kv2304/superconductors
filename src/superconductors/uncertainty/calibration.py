"""How often prediction intervals hold the measured Tc at every confidence level."""

import numpy as np

from superconductors.uncertainty.conformal import conformal


def limits(predictions, calibration=None, level=0.9):
    """Return lower and upper limits, calibrating on the other folds by default."""
    if calibration is not None:
        return conformal(calibration, predictions["predicted"], level)
    low, high = np.empty(len(predictions)), np.empty(len(predictions))
    for fold in predictions["fold"].unique():
        test = (predictions["fold"] == fold).to_numpy()
        low[test], high[test] = conformal(predictions[~test], predictions["predicted"][test], level)
    return low, high


def curve(predictions, calibration, levels):
    """Return the share of measured Tc inside the interval at each level."""
    return [predictions["measured"].between(*limits(predictions, calibration, level)).mean() for level in levels]
