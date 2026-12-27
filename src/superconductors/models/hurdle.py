"""Two-stage model, first whether Tc is above a cutoff, then its value."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBClassifier

from superconductors.models.boosting import xgboost


class Hurdle(RegressorMixin, BaseEstimator):
    """Probability of a high Tc, weighting one regressor above the cutoff and one below."""

    def __init__(self, cutoff=20, n_estimators=400, learning_rate=0.05, max_depth=6):
        self.cutoff = cutoff
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        """Fit the classifier on everything and each regressor on its side of the cutoff."""
        X, y = np.asarray(X), np.asarray(y)
        settings = {"n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
                    "max_depth": self.max_depth}
        high = y > self.cutoff
        self.classifier_ = XGBClassifier(**settings, subsample=0.8, colsample_bytree=0.5, random_state=0)
        self.classifier_.fit(X, high)
        self.above_ = xgboost(**settings).fit(X[high], y[high])
        self.below_ = xgboost(**settings).fit(X[~high], y[~high])
        return self

    def predict(self, X):
        """Return P(high) × Tc above + P(low) × Tc below."""
        X = np.asarray(X)
        p = self.classifier_.predict_proba(X)[:, 1]
        return p * self.above_.predict(X) + (1 - p) * self.below_.predict(X)
