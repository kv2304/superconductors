"""Every model with its preprocessing and a small grid of settings."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from superconductors.models.baselines import NearestNeighbour, Ridge
from superconductors.models.boosting import lightgbm, xgboost
from superconductors.models.gp import GP
from superconductors.models.hurdle import Hurdle
from superconductors.models.mlp import MLP


def pipeline(model):
    """Return the model after filling gaps and scaling, both learned from the training part."""
    return make_pipeline(SimpleImputer(), StandardScaler(), model)


MODELS = {
    "ridge": (pipeline(Ridge()), {"ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]}),
    "neighbour": (pipeline(NearestNeighbour()), {"nearestneighbour__k": [1, 2, 5, 10, 20, 50]}),
    "xgboost": (pipeline(xgboost()), {"xgbregressor__max_depth": [4, 8]}),
    "lightgbm": (pipeline(lightgbm()), {"lgbmregressor__num_leaves": [15, 63]}),
    "hurdle": (pipeline(Hurdle()), {"hurdle__cutoff": [10, 20, 30]}),
    "mlp": (pipeline(MLP()), {"mlp__weight_decay": [0.01, 0.3]}),
    "gp": (pipeline(GP()), {"gp__length": [5, 15], "gp__noise": [0.03, 0.1]}),
}
