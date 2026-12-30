"""Train every model on all the working materials and score it once on the sealed test set."""

import argparse
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from superconductors.analysis.bootstrap import bootstrap, interval, resample
from superconductors.analysis.metrics import scores
from superconductors.analysis.saved import read_predictions
from superconductors.data.table import full_table, working_table
from superconductors.models.registry import MODELS
from superconductors.models.tune import SPACES, OptunaSearch
from superconductors.uncertainty.conformal import conformal
from superconductors.validation.class_out import main_elements
from superconductors.validation.kfold import grouped_folds
from superconductors.validation.nested import grid_search, nested
from superconductors.validation.sealed import is_sealed

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "sealed.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
parser.add_argument("--rehearse", action="store_true", help="test on a working fold with two trials, nothing saved")
args = parser.parse_args()
done = set(pd.read_csv(RESULTS)["model"]) if RESULTS.exists() else set()
if done & set(args.models) and not args.rehearse:
    sys.exit(f"{sorted(done & set(args.models))} already scored, the sealed test is only run once")
optuna.logging.set_verbosity(optuna.logging.WARNING)
storage = None if args.rehearse else f"sqlite:///{PROCESSED / 'optuna.db'}"

if args.rehearse:
    table, columns = working_table(ROOT / "data")
    *_, split = grouped_folds(table)
else:
    table, columns = full_table(ROOT / "data")
    sealed = is_sealed(table, ROOT / "data" / "sealed.csv")
    split = np.flatnonzero(~sealed), np.flatnonzero(sealed)
elements = table["formula"].map(main_elements)
assert not set(elements.iloc[split[0]]) & set(elements.iloc[split[1]])

for model_name in args.models:
    model, grid = MODELS[model_name]

    def search(cv, fold):
        """Return the Optuna search if the model has a space, or else the grid search."""
        if model_name not in SPACES:
            return grid_search(model, grid)(cv, fold)
        return OptunaSearch(model, SPACES[model_name], cv, 2 if args.rehearse else 30, storage, f"{model_name}_sealed")

    predictions, settings = nested(search, table, columns, lambda _: [split], grouped_folds)
    groups = predictions["formula"].map(main_elements)
    measured = predictions["measured"]
    low, high = conformal(read_predictions(PROCESSED, model_name, "grouped", tuned=True), predictions["predicted"])
    hits = measured.between(low, high).to_numpy()
    held, n = resample(np.column_stack([hits, np.ones(len(hits))]), groups).T
    errors, covered = interval(bootstrap(predictions, groups)["mae_K"]), interval(held / n)
    row = pd.DataFrame([{"model": model_name, "groups": groups.nunique(), **scores(predictions, settings),
                         "mae_K_low": errors[0], "mae_K_high": errors[1],
                         "average_mae_K": (measured - measured.mean()).abs().mean(),
                         "coverage": hits.mean(), "coverage_low": covered[0], "coverage_high": covered[1]}]).round(3)
    print(row.to_string(index=False), flush=True)
    if not args.rehearse:
        predictions.to_csv(PROCESSED / f"{model_name}_sealed.csv", index=False)
        row.to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
