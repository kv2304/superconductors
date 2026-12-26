"""Nested validation, with settings chosen without the outer test fold."""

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


def nested(model, grid, table, columns, outer, inner):
    """Return the prediction for each outer test row and the settings chosen in each outer fold."""
    predictions, settings = [], []
    for fold, (train, test) in enumerate(outer(table)):
        work = table.iloc[train].reset_index(drop=True)
        search = GridSearchCV(model, grid, cv=list(inner(work)), scoring="neg_root_mean_squared_error",
                              error_score="raise")
        search.fit(work[columns], work["critical_temp"])
        held_out = table.iloc[test]
        predictions.append(pd.DataFrame({
            "row": test,
            "fold": fold,
            "formula": held_out["formula"].to_numpy(),
            "measured": held_out["critical_temp"].to_numpy(),
            "predicted": np.maximum(search.predict(held_out[columns]), 0),
        }))
        settings.append({"fold": fold, "inner_rmse": -search.best_score_, **search.best_params_})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(settings)
