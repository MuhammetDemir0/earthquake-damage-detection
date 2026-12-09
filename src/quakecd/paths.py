"""Project paths. Everything is resolved from the repository root so scripts work from any cwd."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HF_DIR = DATA / "hf"
RAW = DATA / "raw"
CACHE = DATA / "cache"
RUNS = ROOT / "runs"
FIGURES = ROOT / "report" / "figures"

SPLITS = ("train", "val", "test")
