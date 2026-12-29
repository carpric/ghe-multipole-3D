"""Paths shared by the studies and verification programs."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
OUT = Path(os.environ.get("GHE_RESULTS", ROOT / "results")).resolve()
BOOK = Path(os.environ.get("GHE_WORKBOOK", ROOT / "data" / "data_bhe.xls")).resolve()
FE = OUT / "fe"
CIRC = OUT / "circulation"
STEPS = OUT / "steps"
DEPTH = OUT / "depth"
SEASON = OUT / "seasonal"
LAB = OUT / "sandbox"
PLOTS = OUT / "figures"


def prepare():
    for folder in (CIRC, STEPS, DEPTH, SEASON, LAB, FE, PLOTS):
        folder.mkdir(parents=True, exist_ok=True)


CACHE = OUT / "kernels"
RAW = OUT / "raw"
