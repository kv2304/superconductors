"""The materials every model trains on."""

from pathlib import Path

from superconductors.data.clean import drop_unusable, merge_duplicates
from superconductors.data.load import load
from superconductors.features.bcs import add_bcs_features
from superconductors.validation.sealed import open_part


def full_table(folder, unusable_rows=False):
    """Return every material with all features, including the sealed test set, and the feature names."""
    rows = load(Path(folder) / "raw")
    table = add_bcs_features(merge_duplicates(rows if unusable_rows else drop_unusable(rows)))
    return table, list(table.columns.drop(["formula", "critical_temp"]))


def working_table(folder, unusable_rows=False):
    """Return the materials with all features and without the sealed test set, and the feature names."""
    table, columns = full_table(folder, unusable_rows)
    return open_part(table, Path(folder) / "sealed.csv"), columns
