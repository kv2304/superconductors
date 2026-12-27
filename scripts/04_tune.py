"""Tune the models with Optuna inside every outer fold, saving each trial."""

import argparse
from pathlib import Path

import optuna
import pandas as pd

from superconductors.analysis.metrics import scores
from superconductors.data.table import working_table
from superconductors.models.registry import MODELS
from superconductors.models.tune import SPACES, OptunaSearch
from superconductors.validation.nested import SPLITS, nested

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics_tuned.csv"
PROCESSED.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=SPACES, default=list(SPACES))
parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
parser.add_argument("--trials", type=int, default=30)
parser.add_argument("--quick", action="store_true", help="two trials, nothing saved")
args = parser.parse_args()
optuna.logging.set_verbosity(optuna.logging.WARNING)
storage = None if args.quick else f"sqlite:///{PROCESSED / 'optuna.db'}"
trials = 2 if args.quick else args.trials

table, columns = working_table(ROOT / "data")
for model_name in args.models:
    for split_name in args.splits:
        print(f"{model_name}, {split_name}", flush=True)
        name = f"{model_name}_{split_name.replace(' ', '_')}"

        def search(cv, fold):
            """Return the Optuna search for one outer fold."""
            return OptunaSearch(MODELS[model_name][0], SPACES[model_name], cv, trials, storage, f"{name}_{fold}")

        predictions, settings = nested(search, table, columns, *SPLITS[split_name], verbose=True)
        row = {"model": model_name, "split": split_name, **scores(predictions, settings)}
        print(f"  MAE {row['mae_K']} K, R² {row['r2']}", flush=True)
        if args.quick:
            continue
        predictions.to_csv(PROCESSED / f"{name}_tuned.csv", index=False)
        settings.to_csv(PROCESSED / f"{name}_settings.csv", index=False)
        done = pd.read_csv(METRICS) if METRICS.exists() else pd.DataFrame(columns=["model", "split"])
        done = done[(done["model"] != model_name) | (done["split"] != split_name)]
        pd.concat([done, pd.DataFrame([row])]).to_csv(METRICS, index=False)
