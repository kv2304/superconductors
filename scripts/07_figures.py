"""Draw the headline figure from the saved results."""

import argparse
from pathlib import Path

import pandas as pd

from superconductors.plot import headline

RESULTS = Path(__file__).resolve().parent.parent / "results"

parser = argparse.ArgumentParser()
parser.add_argument("--tuned", action="store_true", help="use the tuned results")
args = parser.parse_args()

suffix = "_tuned" if args.tuned else ""
scores = pd.read_csv(RESULTS / f"bootstrap{suffix}.csv")
intervals = pd.read_csv(RESULTS / f"conformal{suffix}.csv")
headline(scores, intervals).savefig(RESULTS / "figures" / "headline.png", dpi=200)
