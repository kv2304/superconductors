"""How often prediction intervals hold the measured Tc on every split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from superconductors.analysis.bootstrap import interval, resample
from superconductors.analysis.saved import read_predictions
from superconductors.models.registry import MODELS
from superconductors.plot import calibration_curve
from superconductors.uncertainty.calibration import curve, limits
from superconductors.validation.class_out import family, main_elements
from superconductors.validation.nested import SPLITS

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FAMILIES = {"cuprates out": "cuprate", "iron out": "iron"}
LEVELS = np.arange(0.05, 1, 0.05).round(2)

parser = argparse.ArgumentParser()
parser.add_argument("--tuned", action="store_true", help="use the tuned predictions where there are any")
parser.add_argument("--level", type=float, default=0.9)
args = parser.parse_args()

formulas = read_predictions(PROCESSED, "ridge", "random")["formula"].unique()
families = {formula: family(formula) for formula in formulas}
elements = {formula: main_elements(formula) for formula in formulas}

rows, curves = [], []
for model_name in MODELS:
    for split_name in SPLITS:
        predictions, calibration = read_predictions(PROCESSED, model_name, split_name, args.tuned), None
        if split_name in FAMILIES:
            grouped = read_predictions(PROCESSED, model_name, "grouped", args.tuned)
            calibration = grouped[grouped["formula"].map(families) != FAMILIES[split_name]]
        low, high = limits(predictions, calibration, args.level)
        hits = predictions["measured"].between(low, high).to_numpy()
        held, n = resample(np.column_stack([hits, np.ones(len(hits))]), predictions["formula"].map(elements)).T
        ends = interval(held / n)
        rows.append({"model": model_name, "split": split_name, "coverage": hits.mean(),
                     "coverage_low": ends[0], "coverage_high": ends[1], "median_width_K": np.median(high - low)})
        curves.append(pd.DataFrame({"model": model_name, "split": split_name, "level": LEVELS,
                                    "coverage": curve(predictions, calibration, LEVELS)}))

suffix = "_tuned" if args.tuned else ""
table, curves = pd.DataFrame(rows).round(3), pd.concat(curves).round(3)
table.to_csv(RESULTS / f"conformal{suffix}.csv", index=False)
curves.to_csv(RESULTS / f"calibration{suffix}.csv", index=False)
calibration_curve(curves).savefig(RESULTS / "figures" / "calibration.png", dpi=200)
for value in ("coverage", "median_width_K"):
    print(value, table.pivot(index="model", columns="split", values=value)[list(SPLITS)].to_string(), sep="\n")
