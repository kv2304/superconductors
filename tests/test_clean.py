"""Checks the cleaning on made-up rows."""

import numpy as np
import pandas as pd

from superconductors.data.clean import drop_unusable, element_fractions, merge_duplicates
from superconductors.data.table import working_table


def rows(*pairs):
    """Return a table of formulas and critical temperatures."""
    return pd.DataFrame(pairs, columns=["formula", "critical_temp"])


def test_unusable_rows_are_dropped():
    table = rows(("H2S1", 200), ("Y1Ba2Cu3O", 90), ("Y1Ba2Cu3OZ", 90), ("Y1Ba2Cu3O7", 92), ("Os1", 0.7))
    assert list(drop_unusable(table)["formula"]) == ["Y1Ba2Cu3O7", "Os1"]


def test_multiples_of_a_formula_match():
    assert element_fractions("Nb3Sn1") == element_fractions("Sn2Nb6") != element_fractions("Nb3Ge1")


def test_repeats_are_averaged_without_outliers():
    repeats = [("Nb3Sn1", T) for T in (18, 18.1, 17.9, 18, 2)]
    merged = merge_duplicates(rows(*repeats, ("Nb1", 9.2)))
    assert list(merged["formula"]) == ["Nb3Sn1", "Nb1"]
    assert np.allclose(merged["critical_temp"], [18, 9.2])


def test_working_table_from_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    formulas = ["Nb3Sn1", "Nb6Sn2", "H2S1", "Pb1", "V3Si1"]
    pd.DataFrame({"number_of_elements": 2, "critical_temp": [18, 18.2, 200, 7.2, 17]}).to_csv(raw / "train.csv", index=False)
    pd.DataFrame({"material": formulas}).to_csv(raw / "unique_m.csv", index=False)
    pd.Series(["Si-V"], name="main_elements").to_csv(tmp_path / "sealed.csv", index=False)
    table, columns = working_table(tmp_path)
    assert list(table["formula"]) == ["Nb3Sn1", "Pb1"]
    assert np.allclose(table["critical_temp"], [18.1, 7.2])
    assert "debye_temperature" in columns and "critical_temp" not in columns
