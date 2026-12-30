"""Seal the test set, check for leaked columns, and build every split."""

from pathlib import Path

import numpy as np

from superconductors.data.clean import drop_unusable, element_fractions, merge_duplicates
from superconductors.data.load import load
from superconductors.validation.class_out import family, family_out, main_elements
from superconductors.validation.kfold import grouped_folds, random_folds
from superconductors.validation.sealed import is_sealed, open_part, seal

DATA = Path(__file__).resolve().parent.parent / "data"
SEALED = DATA / "sealed.csv"

rows = drop_unusable(load(DATA / "raw"))
columns = rows.columns.drop(["formula", "critical_temp"])
repeats = rows.groupby(rows["formula"].map(element_fractions))[columns]
spread = ((repeats.max() - repeats.min()) / rows[columns].std()).max()
assert spread.max() < 0.02, "a column changes between repeats of one material"
print(f"{len(columns)} columns depend only on the formula")

table = merge_duplicates(rows)
if not SEALED.exists():
    seal(table, SEALED)
work = open_part(table, SEALED)
sealed = table[is_sealed(table, SEALED)]
groups, sealed_groups = (part["formula"].map(main_elements) for part in (work, sealed))
assert not set(groups) & set(sealed_groups)
print(f"sealed {len(sealed)}, left to work with {len(work)}")

splits = {
    "random": list(random_folds(work)),
    "grouped": list(grouped_folds(work)),
    "cuprates out": [family_out(work, "cuprate")],
    "iron out": [family_out(work, "iron")],
}
materials = work["formula"].map(element_fractions)
cuprate = work["formula"].map(family) == "cuprate"
print(f"{'split':14s} train  test  cuprates in test  test groups seen in training")
for name, folds in splits.items():
    for train, test in folds:
        assert not set(train) & set(test)
        assert not set(materials.iloc[train]) & set(materials.iloc[test])
        seen = groups.iloc[test].isin(groups.iloc[train]).mean()
        assert name == "random" or seen == 0
        print(f"{name:14s} {len(train):5d} {len(test):5d}  {np.mean(cuprate.iloc[test]):16.0%}  {seen:.0%}")
