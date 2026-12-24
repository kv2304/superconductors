import pandas as pd
import pytest

from superconductors.validation.class_out import family, family_out, main_elements
from superconductors.validation.kfold import grouped_folds, random_folds
from superconductors.validation.sealed import is_sealed, open_part, seal

METALS = ["Nb", "V", "Ta", "Ti", "Zr", "Mo", "Re", "W", "Hf", "Ru"]
formulas = [f"Y1Ba2Cu3O{6 + x / 10}" for x in range(1, 10)]
formulas += [f"{rare}1Ba2Cu3O7" for rare in ["Nd", "Sm", "Eu", "Gd", "Dy", "Ho", "Er", "Tm"]]
formulas += [f"Fe1Se{x / 10}Te{1 - x / 10:.1f}" for x in range(1, 10)]
formulas += [f"{rare}1Fe1As1O1" for rare in ["La", "Ce", "Pr", "Nd", "Sm", "Gd"]]
formulas += [f"{a}{x}{b}1" for a, b in zip(METALS, METALS[1:]) for x in (1, 2, 3)]
table = pd.DataFrame({"formula": formulas, "critical_temp": 1.0})
groups = table["formula"].map(main_elements)


def test_near_duplicates_share_a_group():
    assert main_elements("Y1Ba2Cu3O6.9") == main_elements("Y1Ba2Cu2.9Zn0.1O7")


def test_family_labels():
    assert [family(f) for f in ("Y1Ba2Cu3O7", "Fe1Se1", "Nb3Sn1")] == ["cuprate", "iron", "other"]
    assert family("Fe0.05Ta1S2") == family("Bi3.9Cu0.1S3O4") == "other"


@pytest.mark.parametrize("folds", [random_folds, grouped_folds])
def test_every_material_is_tested_once(folds):
    tested = [i for _, test in folds(table) for i in test]
    assert sorted(tested) == list(range(len(table)))


def test_grouped_folds_share_no_group():
    for train, test in grouped_folds(table):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_family_out_excludes_family():
    train, test = family_out(table, "cuprate")
    assert set(table["formula"].iloc[test].map(family)) == {"cuprate"}
    assert "cuprate" not in set(table["formula"].iloc[train].map(family))


def test_sealed_groups_stay_out(tmp_path):
    path = tmp_path / "sealed.csv"
    seal(table, path)
    work = open_part(table, path)
    assert is_sealed(table, path).sum() + len(work) == len(table)
    assert not set(work["formula"].map(main_elements)) & set(groups[is_sealed(table, path)])
    with pytest.raises(FileExistsError):
        seal(table, path)
