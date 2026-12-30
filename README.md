# superconductors

Predicts superconducting critical temperatures from chemical formulas with seven ML models. Tests whether they still work on families of superconductors they never saw.

<p align="center">
  <img src="results/figures/README.png" alt="Predicted against measured critical temperature with every family in training, without cuprates, and without iron-based superconductors" width="850">
</p>

XGBoost predictions for materials kept out of training. The dashed line is a perfect prediction.

## Run

Needs Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/01_prepare_data.py
jupyter notebook notebooks/02_extrapolation.ipynb
```

Uses the saved results, no retraining needed.

## Accuracy and speed

| Mean absolute error (K) | Random | Grouped | Cuprates out | Iron out | Test set |
|---|---|---|---|---|---|
| XGBoost | 4.6 | 9.2 | 29.2 | 15.3 | 7.6 |
| Neural network | 6.0 | 9.4 | 27.9 | 14.9 | 9.0 |
| Nearest neighbour | 5.1 | 10.7 | 31.2 | 16.8 | 10.0 |
| Guessing the test set's average | 26.0 | 26.0 | 26.8 | 9.9 | 29.0 |

All seven models are in `notebooks/02_extrapolation.ipynb`. XGBoost's 90% intervals hold 90% of materials on the grouped split, but only 37% of unseen cuprates and 23% of unseen iron-based superconductors.

Grouped keeps materials with the same main elements together. The test set is 2,732 materials set aside at the start and scored once.

Hyperparameter tuning with [Optuna](https://arxiv.org/abs/1907.10902) took 4.8 hours on an M2 CPU.

## Equations

```math
\mathrm{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left| \hat{T}_{c,i} - T_{c,i} \right| \qquad (1)
```

```math
\hat{T}_c \pm q_{0.9}\left( \left| \hat{T}_c - T_c \right| \right) \qquad (2)
```

```math
T_c \propto \theta_D \exp\left( -\frac{1}{N(0)V} \right) \qquad (3)
```

(1) is the error. (2) is the prediction interval, where $q_{0.9}$ is the 90% quantile of the errors on held-out materials with a similar predicted $T_c$. (3) is the BCS formula behind the physics-based features, such as the Debye temperature $\theta_D$.

Data from [Hamidieh (2018)](https://doi.org/10.1016/j.commatsci.2018.07.052), Debye temperatures from [Stewart (1983)](https://doi.org/10.1063/1.1137207), see `data/README.md`.
