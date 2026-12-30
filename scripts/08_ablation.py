"""Train on all, generic, and physics-based features, to see what each set adds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from superconductors.analysis.ablation import average_seeds, feature_sets, refit, seed_settings
from superconductors.analysis.bootstrap import bootstrap, interval
from superconductors.data.table import working_table
from superconductors.models.registry import MODELS
from superconductors.validation.class_out import main_elements
from superconductors.validation.nested import SPLITS, grid_search, nested

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", choices=MODELS, default=["ridge", "xgboost"])
parser.add_argument("--seeds", type=int, default=5)
args = parser.parse_args()

table, columns = working_table(ROOT / "data")
rng = np.random.default_rng(0)
rows = []
for model_name in args.models:
    model, grid = MODELS[model_name]
    seeds = args.seeds if seed_settings(model, 0) else 1
    for split_name, (outer, inner) in SPLITS.items():
        folds = list(outer(table))
        errors, draws = {}, {}
        for set_name, names in feature_sets(columns).items():
            first, settings = nested(grid_search(model, grid), table, names, lambda _: folds, inner)
            runs = [first] + [refit(model, settings, table, names, folds, seed) for seed in range(1, seeds)]
            groups = first["formula"].map(main_elements)
            errors[set_name] = np.array([(run["predicted"] - run["measured"]).abs().mean() for run in runs])
            draws[set_name] = average_seeds(np.array([bootstrap(run, groups)["mae_K"] for run in runs]), rng)
            low, high = interval(draws[set_name] - draws["all"]) if set_name != "all" else (0, 0)
            rows.append({"model": model_name, "split": split_name, "features": set_name, "count": len(names),
                         "seeds": seeds, "mae_K": errors[set_name].mean(),
                         "mae_K_min": errors[set_name].min(), "mae_K_max": errors[set_name].max(),
                         "change_K": errors[set_name].mean() - errors["all"].mean(),
                         "change_K_low": low, "change_K_high": high})
            print(*rows[-1].values(), flush=True)

results = pd.DataFrame(rows).round(3)
results.to_csv(ROOT / "results" / "ablation.csv", index=False)
print(results.to_string(index=False))
