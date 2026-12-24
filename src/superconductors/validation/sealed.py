"""Test set, set aside before training and evaluated once."""

import pandas as pd

from superconductors.validation.class_out import main_elements
from superconductors.validation.kfold import grouped_folds


def seal(table, path):
    """Save the main elements of a fifth of the materials as the sealed test set, only once."""
    if path.exists():
        raise FileExistsError(f"{path} is already sealed")
    *_, (_, test) = grouped_folds(table)  # the first folds are mostly one large group, e.g. YBCO
    groups = table["formula"].iloc[test].map(main_elements)
    pd.Series(sorted(groups.unique()), name="main_elements").to_csv(path, index=False)


def open_part(table, path):
    """Return the materials to train and validate on, without the sealed test set."""
    return table[~is_sealed(table, path)].reset_index(drop=True)


def is_sealed(table, path):
    """Return whether each material is in the sealed test set."""
    sealed = pd.read_csv(path, keep_default_na=False)["main_elements"]
    return table["formula"].map(main_elements).isin(sealed)
