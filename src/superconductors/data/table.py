"""The materials every model trains on."""

from pathlib import Path

from superconductors.data.clean import drop_unusable, merge_duplicates
from superconductors.data.load import load
from superconductors.features.bcs import add_bcs_features
from superconductors.validation.sealed import open_part


def working_table(folder):
    """Return the clean materials with all features and without the sealed test set, and the feature names."""
    folder = Path(folder)
    table = merge_duplicates(drop_unusable(load(folder / "raw")))
    table = add_bcs_features(open_part(table, folder / "sealed.csv"))
    return table, list(table.columns.drop(["formula", "critical_temp"]))
