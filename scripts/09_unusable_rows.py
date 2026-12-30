"""Score the models with the unusable rows left in, to see how much removing them matters."""

import argparse
from pathlib import Path

import pandas as pd

from superconductors.analysis.metrics import scores
from superconductors.data.table import working_table
from superconductors.models.registry import MODELS
from superconductors.validation.nested import SPLITS, grid_search, nested

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=MODELS, default=["ridge", "xgboost"])
args = parser.parse_args()

rows = []
for unusable_rows in (False, True):
    table, columns = working_table(ROOT / "data", unusable_rows)
    for model_name in args.models:
        for split_name, (outer, inner) in SPLITS.items():
            predictions, settings = nested(grid_search(*MODELS[model_name]), table, columns, outer, inner)
            rows.append({"model": model_name, "split": split_name, "unusable_rows": unusable_rows, **scores(predictions, settings)})
            print(*rows[-1].values(), flush=True)

pd.DataFrame(rows).to_csv(ROOT / "results" / "unusable_rows.csv", index=False)
