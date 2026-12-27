"""Saved predictions of each model."""

import pandas as pd


def read_predictions(folder, model_name, split_name, tuned=False):
    """Return the predictions of a model on a split, tuned if asked for and available."""
    path = folder / f"{model_name}_{split_name.replace(' ', '_')}.csv"
    better = path.with_stem(f"{path.stem}_tuned")
    return pd.read_csv(better if tuned and better.exists() else path)
