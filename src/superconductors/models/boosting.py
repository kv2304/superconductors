"""Gradient-boosted trees."""

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def xgboost(**settings):
    """Return xgboost with settings suited to 10,000 materials."""
    defaults = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
                "subsample": 0.8, "colsample_bytree": 0.5}
    return XGBRegressor(**{**defaults, **settings}, random_state=0)


def lightgbm(**settings):
    """Return lightgbm with settings suited to 10,000 materials."""
    defaults = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5}
    return LGBMRegressor(**{**defaults, **settings}, random_state=0, verbose=-1)
