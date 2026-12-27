"""Conformal prediction intervals from held-out errors."""

import numpy as np


def half_width(errors, level):
    """Return the error that covers the given share of new points."""
    rank = int(np.ceil((len(errors) + 1) * level))
    return np.sort(np.abs(errors))[rank - 1] if rank <= len(errors) else np.inf


def conformal(calibration, predicted, level=0.9, bins=5):
    """Return lower and upper limits, with a separate width for each range of predicted Tc."""
    predicted = np.asarray(predicted)
    guess = calibration["predicted"].to_numpy()
    errors = calibration["measured"].to_numpy() - guess
    edges = np.quantile(guess, np.linspace(0, 1, bins + 1)[1:-1])
    members = np.searchsorted(edges, guess, side="right")
    widths = np.array([half_width(errors[members == i], level) for i in range(bins)])
    width = widths[np.searchsorted(edges, predicted, side="right")]
    return np.maximum(predicted - width, 0), predicted + width
