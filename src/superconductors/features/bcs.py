"""Features from BCS theory and Matthias' rules."""

from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

DEBYE = pd.read_csv(Path(__file__).with_name("debye.csv"), index_col="element", keep_default_na=False)
DEBYE = DEBYE["debye_temperature_K"].to_dict()
MATTHIAS_PEAKS = [5, 7]


def valence_electrons(element):
    """Return the number of electrons outside the closed shells, from the group."""
    return element.group if element.group <= 12 else element.group - 10


def bcs_features(formula):
    """Return the BCS features of a formula, weighted by its element fractions."""
    composition = Composition(formula).fractional_composition
    x = np.array(list(composition.values()))
    m = np.array([float(element.atomic_mass) for element in composition])
    n = np.array([valence_electrons(element) for element in composition])
    chi = np.array([element.X for element in composition])
    theta = np.array([DEBYE.get(element.symbol, np.nan) for element in composition])

    known = ~np.isnan(theta)
    n_mean, chi_mean = x @ n, x @ chi
    return {
        "debye_temperature": x[known] @ theta[known] / x[known].sum() if known.any() else np.nan,
        "debye_unknown_fraction": x[~known].sum(),
        "inverse_sqrt_mass": x @ m**-0.5,
        "valence_electrons": n_mean,
        "matthias_distance": min(abs(n_mean - peak) for peak in MATTHIAS_PEAKS),
        "electronegativity_mean": chi_mean,
        "electronegativity_std": np.sqrt(x @ (chi - chi_mean) ** 2),
    }


def add_bcs_features(table):
    """Return the table with the BCS features of each formula."""
    features = pd.DataFrame(table["formula"].map(bcs_features).tolist(), index=table.index)
    return table.join(features)
