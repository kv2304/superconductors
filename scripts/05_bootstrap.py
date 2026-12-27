"""Confidence intervals on every score, and on the gap to the best model of each split."""

import argparse
from pathlib import Path

import pandas as pd

from superconductors.analysis.bootstrap import bootstrap, interval
from superconductors.analysis.saved import read_predictions
from superconductors.models.registry import MODELS
from superconductors.validation.class_out import main_elements
from superconductors.validation.nested import SPLITS

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

parser = argparse.ArgumentParser()
parser.add_argument("--tuned", action="store_true", help="use the tuned predictions where there are any")
args = parser.parse_args()

rows = []
for split_name in SPLITS:
    draws, groups = {}, None
    for model_name in MODELS:
        predictions = read_predictions(PROCESSED, model_name, split_name, args.tuned).sort_values("row")
        if groups is None:
            order, groups = predictions["row"].to_numpy(), predictions["formula"].map(main_elements)
        assert (predictions["row"].to_numpy() == order).all()
        draws[model_name] = bootstrap(predictions, groups.to_numpy())
        error = (predictions["predicted"] - predictions["measured"]).abs().mean()
        row = {"model": model_name, "split": split_name, "groups": groups.nunique(), "mae_K": error,
               "average_mae_K": (predictions["measured"] - predictions["measured"].mean()).abs().mean()}
        for score in ("mae_K", "rmse_K", "r2"):
            row[f"{score}_low"], row[f"{score}_high"] = interval(draws[model_name][score])
        rows.append(row)
    here = rows[-len(MODELS):]
    best = min(here, key=lambda row: row["mae_K"])
    for row in here:
        gap = draws[row["model"]]["mae_K"] - draws[best["model"]]["mae_K"]
        row["gap_K"] = row["mae_K"] - best["mae_K"]
        row["gap_K_low"], row["gap_K_high"] = interval(gap)

table = pd.DataFrame(rows).round(3)
table.to_csv(ROOT / "results" / f"bootstrap{'_tuned' if args.tuned else ''}.csv", index=False)
print(table.to_string(index=False))
