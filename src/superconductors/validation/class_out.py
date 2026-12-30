"""Leave out a whole family of superconductors."""

import numpy as np
from pymatgen.core import Composition

DOPANT = 0.03


def main_elements(formula):
    """Return the elements of a formula, leaving out dopants below 3% of the atoms."""
    fractions = Composition(formula).fractional_composition
    return "-".join(sorted(element.symbol for element, x in fractions.items() if x >= DOPANT))


def family(formula):
    """Return whether a formula is a cuprate, iron-based, or neither, ignoring dopants."""
    elements = set(main_elements(formula).split("-"))
    if {"Cu", "O"} <= elements:
        return "cuprate"
    if "Fe" in elements and elements & {"P", "As", "S", "Se", "Te"}:
        return "iron"
    return "other"


def family_out(table, name):
    """Return train rows without a family and test rows from it."""
    held_out = table["formula"].map(family) == name
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)
