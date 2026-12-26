"""Train each model with nested validation on every split."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from superconductors.data.clean import drop_unusable, merge_duplicates
from superconductors.data.load import load
from superconductors.features.bcs import add_bcs_features
from superconductors.plot import parity_and_residuals
from superconductors.validation.nested import SPLITS, nested
from superconductors.validation.sealed import open_part

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results" / "figures"
PROCESSED = ROOT / "data" / "processed"
FIGURES.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(exist_ok=True)

MODELS = {
    "ridge": (
        make_pipeline(SimpleImputer(), StandardScaler(), Ridge()),
        {"ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]},
    ),
}

table = merge_duplicates(drop_unusable(load(ROOT / "data" / "raw")))
table = add_bcs_features(open_part(table, ROOT / "data" / "sealed.csv"))
columns = list(table.columns.drop(["formula", "critical_temp"]))

metrics = []
for model_name, (model, grid) in MODELS.items():
    for split_name, (outer, inner) in SPLITS.items():
        predictions, settings = nested(model, grid, table, columns, outer, inner)
        name = f"{model_name}_{split_name.replace(' ', '_')}"
        predictions.to_csv(PROCESSED / f"{name}.csv", index=False)
        parity_and_residuals(predictions, f"{model_name}, {split_name}").savefig(FIGURES / f"{name}.png", dpi=200)
        plt.close()
        truth, guess = predictions["measured"], predictions["predicted"]
        metrics.append({
            "model": model_name,
            "split": split_name,
            "tested": len(predictions),
            "r2": round(r2_score(truth, guess), 3),
            "rmse_K": round(root_mean_squared_error(truth, guess), 2),
            "mae_K": round(mean_absolute_error(truth, guess), 2),
            "inner_rmse_K": round(float(settings["inner_rmse"].mean()), 2),
        })
        print(metrics[-1], settings.drop(columns=["fold", "inner_rmse"]).to_dict("list"), flush=True)
pd.DataFrame(metrics).to_csv(ROOT / "results" / "metrics.csv", index=False)
