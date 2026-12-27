"""How often 90% prediction intervals hold the measured Tc on every split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from superconductors.analysis.bootstrap import interval, resample
from superconductors.analysis.saved import read_predictions
from superconductors.models.registry import MODELS
from superconductors.uncertainty.conformal import conformal
from superconductors.validation.class_out import family, main_elements
from superconductors.validation.nested import SPLITS

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FAMILIES = {"cuprates out": "cuprate", "iron out": "iron"}

parser = argparse.ArgumentParser()
parser.add_argument("--tuned", action="store_true", help="use the tuned predictions where there are any")
parser.add_argument("--level", type=float, default=0.9)
args = parser.parse_args()

formulas = read_predictions(PROCESSED, "ridge", "random")["formula"].unique()
families = {formula: family(formula) for formula in formulas}
elements = {formula: main_elements(formula) for formula in formulas}

rows = []
for model_name in MODELS:
    for split_name in SPLITS:
        predictions = read_predictions(PROCESSED, model_name, split_name, args.tuned)
        low, high = np.empty(len(predictions)), np.empty(len(predictions))
        if split_name in FAMILIES:
            grouped = read_predictions(PROCESSED, model_name, "grouped", args.tuned)
            calibration = grouped[grouped["formula"].map(families) != FAMILIES[split_name]]
            low, high = conformal(calibration, predictions["predicted"], args.level)
        else:
            for fold in predictions["fold"].unique():
                test = (predictions["fold"] == fold).to_numpy()
                low[test], high[test] = conformal(predictions[~test], predictions["predicted"][test], args.level)
        hits = predictions["measured"].between(low, high).to_numpy()
        held, n = resample(np.column_stack([hits, np.ones(len(hits))]), predictions["formula"].map(elements)).T
        ends = interval(held / n)
        rows.append({"model": model_name, "split": split_name, "coverage": hits.mean(),
                     "coverage_low": ends[0], "coverage_high": ends[1], "median_width_K": np.median(high - low)})

table = pd.DataFrame(rows).round(3)
table.to_csv(ROOT / "results" / f"conformal{'_tuned' if args.tuned else ''}.csv", index=False)
for value in ("coverage", "median_width_K"):
    print(value, table.pivot(index="model", columns="split", values=value)[list(SPLITS)].to_string(), sep="\n")
