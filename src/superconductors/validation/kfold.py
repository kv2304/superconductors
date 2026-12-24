"""Random folds, and folds that keep near-duplicate materials together."""

from sklearn.model_selection import KFold, StratifiedGroupKFold

from superconductors.validation.class_out import family, main_elements


def random_folds(table, folds=5, seed=0):
    """Yield train and test rows chosen at random."""
    yield from KFold(folds, shuffle=True, random_state=seed).split(table)


def grouped_folds(table, folds=5, seed=0):
    """Yield train and test rows with no main elements in common, and similar shares of each family."""
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    yield from splitter.split(table, table["formula"].map(family), table["formula"].map(main_elements))
