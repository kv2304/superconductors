"""Feature sets with and without the physics-based features, trained on several seeds."""

import numpy as np
import pandas as pd
from sklearn.base import clone

from superconductors.features.bcs import bcs_features

PHYSICS = list(bcs_features("Nb"))


def feature_sets(columns):
    """Return the names of all the features, the generic ones and the physics-based ones."""
    generic = [name for name in columns if name not in PHYSICS]
    return {"all": list(columns), "generic": generic, "physics": PHYSICS}


def seed_settings(model, seed):
    """Return the settings that fix the randomness of a model, empty if it has none."""
    return {name: seed for name in model.get_params() if name.endswith(("__random_state", "__seed"))}


def refit(model, settings, table, columns, folds, seed):
    """Return predictions with the settings already chosen in each fold and a new seed."""
    predictions = []
    for (train, test), chosen in zip(folds, settings.drop(columns=["fold", "inner_rmse"]).to_dict("records"), strict=True):
        fitted = clone(model).set_params(**chosen, **seed_settings(model, seed))
        fitted.fit(table[columns].iloc[train], table["critical_temp"].iloc[train])
        held_out = table.iloc[test]
        predictions.append(pd.DataFrame({
            "row": test,
            "formula": held_out["formula"].to_numpy(),
            "measured": held_out["critical_temp"].to_numpy(),
            "predicted": np.maximum(fitted.predict(held_out[columns]), 0),
        }))
    return pd.concat(predictions, ignore_index=True)


def average_seeds(draws, rng):
    """Return the average over a random choice of seeds in each resample, one row per seed in draws."""
    seeds, resamples = draws.shape
    return draws[rng.integers(seeds, size=draws.shape), np.arange(resamples)].mean(axis=0)
