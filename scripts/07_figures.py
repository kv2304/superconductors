"""Draw the README figure from the saved predictions."""

import argparse
from pathlib import Path

from superconductors.analysis.saved import read_predictions
from superconductors.plot import unseen_families

ROOT = Path(__file__).resolve().parent.parent
PANELS = {
    "grouped": "Every family in training",
    "cuprates out": "No cuprates in training",
    "iron out": "No iron-based in training",
}

parser = argparse.ArgumentParser()
parser.add_argument("--tuned", action="store_true", help="use the tuned predictions")
args = parser.parse_args()

panels = {title: read_predictions(ROOT / "data" / "processed", "xgboost", split_name, args.tuned)
          for split_name, title in PANELS.items()}
unseen_families(panels).savefig(ROOT / "results" / "figures" / "README.png", dpi=200)
