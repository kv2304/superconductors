"""Optuna search over model settings."""

import numpy as np
import optuna
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import root_mean_squared_error


def trees(trial):
    """Return settings shared by the tree models."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
    }


def sampling(trial):
    """Return how boosting samples rows and columns, and its penalty."""
    return {
        "subsample": trial.suggest_float("subsample", 0.5, 1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
    }


SPACES = {
    "xgboost": lambda trial: {
        **trees(trial), **sampling(trial),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
    },
    "lightgbm": lambda trial: {
        **trees(trial), **sampling(trial),
        "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
    },
    "hurdle": lambda trial: {
        **trees(trial),
        "cutoff": trial.suggest_float("cutoff", 5, 40),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
    },
    "mlp": lambda trial: {
        "width": trial.suggest_categorical("width", [64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0, 0.5),
        "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1, log=True),
        "epochs": trial.suggest_int("epochs", 20, 100, step=20),
    },
}


class OptunaSearch(RegressorMixin, BaseEstimator):
    """Chooses settings on the inner folds, then refits on all of the training part."""

    def __init__(self, model, space, cv, trials=30, storage=None, name=None):
        self.model = model
        self.space = space
        self.cv = cv
        self.trials = trials
        self.storage = storage
        self.name = name

    def with_settings(self, settings):
        """Return a new model, naming the settings by the last pipeline step."""
        step = self.model.steps[-1][0]
        return clone(self.model).set_params(**{f"{step}__{key}": value for key, value in settings.items()})

    def fit(self, X, y):
        """Run the trials that are left and refit the best one."""
        def inner_rmse(trial):
            settings, errors = self.space(trial), []
            for fold, (train, test) in enumerate(self.cv):
                model = self.with_settings(settings).fit(X.iloc[train], y.iloc[train])
                errors.append(root_mean_squared_error(y.iloc[test], model.predict(X.iloc[test])))
                trial.report(np.mean(errors), fold)
                if trial.should_prune():
                    raise optuna.TrialPruned
            return np.mean(errors)

        study = optuna.create_study(
            study_name=self.name, storage=self.storage, load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=0),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
        )
        finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        study.optimize(inner_rmse, n_trials=max(0, self.trials - len(study.get_trials(states=finished))))
        self.best_params_, self.best_score_ = study.best_params, -study.best_value
        self.best_model_ = self.with_settings(study.best_params).fit(X, y)
        return self

    def predict(self, X):
        """Predict with the best model."""
        return self.best_model_.predict(X)
