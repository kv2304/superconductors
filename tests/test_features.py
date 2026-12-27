"""Checks the BCS features against values worked out by hand."""

import numpy as np
import pytest
from pymatgen.core import Element

from superconductors.features.bcs import DEBYE, bcs_features, valence_electrons


@pytest.mark.parametrize("symbol, electrons", [("Nb", 5), ("Cu", 11), ("Zn", 12), ("Sn", 4), ("O", 6)])
def test_valence_electrons(symbol, electrons):
    assert valence_electrons(Element(symbol)) == electrons


def test_nb3sn_by_hand():
    features = bcs_features("Nb3Sn1")
    assert np.isclose(features["debye_temperature"], (3 * DEBYE["Nb"] + DEBYE["Sn"]) / 4)
    assert np.isclose(features["inverse_sqrt_mass"], (3 * 92.906**-0.5 + 118.71**-0.5) / 4, rtol=1e-4)
    assert np.isclose(features["valence_electrons"], 4.75)
    assert np.isclose(features["matthias_distance"], 0.25)


def test_unknown_debye_is_left_out():
    features = bcs_features("Nb1O1")
    assert features["debye_temperature"] == DEBYE["Nb"]
    assert np.isclose(features["debye_unknown_fraction"], 0.5)
    assert np.isnan(bcs_features("O2")["debye_temperature"])


def test_features_ignore_formula_size():
    one, two = bcs_features("Nb3Sn1"), bcs_features("Nb6Sn2")
    assert np.allclose(list(one.values()), list(two.values()))
