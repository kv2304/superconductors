"""Confidence intervals from resampling groups of similar materials."""

import numpy as np
import pandas as pd


def resample(columns, groups, draws=2000, seed=0):
    """Return the column totals of each resample of the groups."""
    codes, names = pd.factorize(np.asarray(groups))
    totals = np.zeros((len(names), columns.shape[1]))
    np.add.at(totals, codes, columns)
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws) @ totals


def bootstrap(predictions, groups, draws=2000, seed=0):
    """Return the MAE, RMSE, and R² of each resample of the groups."""
    truth = predictions["measured"].to_numpy()
    error = predictions["predicted"].to_numpy() - truth
    columns = np.column_stack([np.ones_like(truth), np.abs(error), error**2, truth, truth**2])
    n, absolute, squared, total, total_squared = resample(columns, groups, draws, seed).T
    return pd.DataFrame({
        "mae_K": absolute / n,
        "rmse_K": np.sqrt(squared / n),
        "r2": 1 - squared / (total_squared - total**2 / n),
    })


def interval(values, level=0.95):
    """Return the lower and upper ends of the middle share of the values."""
    return np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
