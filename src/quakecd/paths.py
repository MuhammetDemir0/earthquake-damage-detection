"""Project paths. Everything is resolved from the repository root so scripts work from any cwd."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# QUAKECD_DATA moves the (large, gitignored) data folder out of the repository, e.g. when the
# repository sits in a cloud-synced folder such as iCloud Documents.
DATA = Path(os.environ.get("QUAKECD_DATA", ROOT / "data")).expanduser()
HF_DIR = DATA / "hf"
RAW = DATA / "raw"
CACHE = DATA / "cache"
RUNS = ROOT / "runs"
FIGURES = ROOT / "report" / "figures"

SPLITS = ("train", "val", "test")
