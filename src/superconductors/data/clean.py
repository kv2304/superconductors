"""One row per material."""

from pymatgen.core import Composition


def element_fractions(formula):
    """Return the element fractions of a formula, the same for any multiple of it."""
    fractions = Composition(formula).fractional_composition
    return tuple(sorted((element.symbol, round(x, 4)) for element, x in fractions.items()))


def merge_duplicates(table):
    """Keep one row per material with the median of its critical temperatures."""
    material = table["formula"].map(element_fractions)
    median = table.groupby(material)["critical_temp"].transform("median")
    return table.assign(critical_temp=median)[~material.duplicated()].reset_index(drop=True)
