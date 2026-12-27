"""Small neural network."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

torch.set_num_threads(1)  # more threads freeze next to xgboost and lightgbm on macOS


def network(features, width, dropout):
    """Return two hidden layers and one output."""
    return nn.Sequential(
        nn.Linear(features, width), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(width, 1),
    )


class MLP(RegressorMixin, BaseEstimator):
    """Neural network trained on the mean squared error with AdamW."""

    def __init__(self, width=128, dropout=0.1, lr=3e-3, weight_decay=1e-2, epochs=60, batch=256, seed=0):
        self.width = width
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch = batch
        self.seed = seed

    def fit(self, X, y):
        """Train on random batches while the learning rate falls to zero."""
        torch.manual_seed(self.seed)
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.mean_, self.std_ = y.mean(), y.std()
        y = (y - self.mean_) / self.std_
        self.network_ = network(X.shape[1], self.width, self.dropout)
        optimiser = torch.optim.AdamW(self.network_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, self.epochs)
        for _ in range(self.epochs):
            for rows in torch.randperm(len(X)).split(self.batch):
                loss = nn.functional.mse_loss(self.network_(X[rows]).squeeze(1), y[rows])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            schedule.step()
        self.network_.eval()
        return self

    @torch.no_grad()
    def predict(self, X):
        """Return Tc in kelvin."""
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        return (self.network_(X).squeeze(1) * self.std_ + self.mean_).numpy()
