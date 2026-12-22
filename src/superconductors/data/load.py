"""UCI superconductivity data (Hamidieh 2018)."""

from pathlib import Path

import pandas as pd


def load(folder):
    """Read the UCI features and critical temperatures with their formulas."""
    folder = Path(folder)
    table = pd.read_csv(folder / "train.csv")
    formulas = pd.read_csv(folder / "unique_m.csv", usecols=["material"])
    return table.assign(formula=formulas["material"].str.strip())
