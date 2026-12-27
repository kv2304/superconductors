"""Nested validation, with settings chosen without the outer test fold."""

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from superconductors.validation.class_out import family_out
from superconductors.validation.kfold import grouped_folds, random_folds

SPLITS = {
    "random": (random_folds, random_folds),
    "grouped": (grouped_folds, grouped_folds),
    "cuprates out": (lambda table: [family_out(table, "cuprate")], grouped_folds),
    "iron out": (lambda table: [family_out(table, "iron")], grouped_folds),
}


def grid_search(model, grid):
    """Return a search that tries every setting in the grid."""
    def search(cv, fold):
        return GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", error_score="raise")
    return search


def nested(search, table, columns, outer, inner, verbose=False):
    """Return the prediction for each outer test row and the settings chosen in each outer fold."""
    predictions, settings = [], []
    for fold, (train, test) in enumerate(outer(table)):
        start = time.time()
        work = table.iloc[train].reset_index(drop=True)
        model = search(list(inner(work)), fold)
        model.fit(work[columns], work["critical_temp"])
        held_out = table.iloc[test]
        predictions.append(pd.DataFrame({
            "row": test,
            "fold": fold,
            "formula": held_out["formula"].to_numpy(),
            "measured": held_out["critical_temp"].to_numpy(),
            "predicted": np.maximum(model.predict(held_out[columns]), 0),
        }))
        settings.append({"fold": fold, "inner_rmse": -model.best_score_, **model.best_params_})
        if verbose:
            print(f"  fold {fold + 1}: {time.time() - start:.0f} s, {model.best_params_}", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(settings)
