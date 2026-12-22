"""Download the UCI superconductivity data."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

if not (RAW / "train.csv").exists():
    RAW.mkdir(parents=True, exist_ok=True)
    ZipFile(BytesIO(urlopen(URL).read())).extractall(RAW)
