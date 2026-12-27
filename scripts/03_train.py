"""Train each model with nested validation on every split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from superconductors.analysis.metrics import scores
from superconductors.data.table import working_table
from superconductors.models.registry import MODELS
from superconductors.plot import parity_and_residuals
from superconductors.validation.nested import SPLITS, grid_search, nested

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results" / "figures"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics.csv"
FIGURES.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
args = parser.parse_args()

table, columns = working_table(ROOT / "data")
for model_name in args.models:
    rows = []
    for split_name, (outer, inner) in SPLITS.items():
        print(f"{model_name}, {split_name}", flush=True)
        predictions, settings = nested(grid_search(*MODELS[model_name]), table, columns, outer, inner, verbose=True)
        name = f"{model_name}_{split_name.replace(' ', '_')}"
        predictions.to_csv(PROCESSED / f"{name}.csv", index=False)
        parity_and_residuals(predictions, f"{model_name}, {split_name}").savefig(FIGURES / f"{name}.png", dpi=200)
        plt.close()
        rows.append({"model": model_name, "split": split_name, **scores(predictions, settings)})
        print(f"  MAE {rows[-1]['mae_K']} K, R² {rows[-1]['r2']}", flush=True)
    done = pd.read_csv(METRICS) if METRICS.exists() else pd.DataFrame(columns=["model"])
    pd.concat([done[done["model"] != model_name], pd.DataFrame(rows)]).to_csv(METRICS, index=False)

print(pd.read_csv(METRICS).pivot(index="model", columns="split", values="mae_K")[list(SPLITS)].to_string())
