"""One row per material."""

from pymatgen.core import Composition

HIGH_PRESSURE = ["H2S1"]
MISTYPED = ["Pr185Ce0.15Cu1O4", "La1.85Sr0.15Cu98Ni0.02O4"]
UNKNOWN_OXYGEN = r"O(?![0-9a-z.])"


def drop_unusable(table):
    """Remove high-pressure results, mistyped formulas and unknown oxygen contents."""
    unusable = table["formula"].isin(HIGH_PRESSURE + MISTYPED)
    unusable |= table["formula"].str.contains(UNKNOWN_OXYGEN)
    return table[~unusable].reset_index(drop=True)


def element_fractions(formula):
    """Return the element fractions of a formula, the same for any multiple of it."""
    fractions = Composition(formula).fractional_composition
    return tuple(sorted((element.symbol, round(x, 4)) for element, x in fractions.items()))


def merge_duplicates(table):
    """Average the repeats of each material, leaving out outliers beyond 1.5 IQR."""
    material = table["formula"].map(element_fractions)
    repeats = table.groupby(material)["critical_temp"]
    q1, q3 = repeats.transform("quantile", 0.25), repeats.transform("quantile", 0.75)
    margin = 1.5 * (q3 - q1)
    typical = table["critical_temp"].between(q1 - margin, q3 + margin)
    mean = table["critical_temp"].where(typical).groupby(material).transform("mean")
    return table.assign(critical_temp=mean)[~material.duplicated()].reset_index(drop=True)
