# Data

The raw files go in `data/raw/` and are not in the repo. `scripts/01_prepare_data.py` downloads them.

| File | Source | Licence |
|---|---|---|
| `raw/train.csv`, `raw/unique_m.csv` | [UCI Superconductivty Data](https://doi.org/10.24432/C53P47), Hamidieh (2018) | CC BY 4.0 |
| `sealed.csv` | Main elements of the sealed test set, from `scripts/02_validation.py` | |
| `src/superconductors/features/debye.csv` | Low-temperature Debye temperatures, Table I of [Stewart (1983)](https://doi.org/10.1063/1.1137207) | Values cited from the paper |

## Known issues

- Rows that are high-pressure, retracted, surface-only, mistyped, or missing their oxygen content are left out, listed in `src/superconductors/data/clean.py`.
- Some of those rows were found by looking at high Tc before the test set was sealed.
- Debye temperatures differ between sources. Against Kittel the median difference is 1%, but it is over 10% for Se (152.5 and 90 K), U (248 and 207 K), Lu and Dy (183 and 210 K), and Y (248 and 280 K).
- Carbon is graphite (413 K), not diamond (2230 K), and lanthanum is the α phase (150 K).
