"""Reading the unpacked KATE-CD pairs.

Contract used by every module (classical, deep, evaluation):
    pre, post : (H, W, 3) uint8 RGB
    mask      : (H, W) uint8 in {0, 1}, 1 = damaged building pixel
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from quakecd.paths import RAW


@dataclass(frozen=True)
class Pair:
    split: str
    idx: int
    pre: np.ndarray
    post: np.ndarray
    mask: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.split}/{self.idx:04d}"


def _read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_pair(split: str, idx: int, root: Path = RAW) -> Pair:
    """`root`: a folder with the data/raw layout (default KATE-CD; e.g. data/medbfs)."""
    stem = Path(root) / split / f"{idx:04d}"
    mask = cv2.imread(f"{stem}_mask.png", cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"{stem}_mask.png (run: python -m quakecd.data.hf_download)")
    return Pair(split, idx, _read_rgb(f"{stem}_pre.png"), _read_rgb(f"{stem}_post.png"),
                (mask > 127).astype(np.uint8))


def manifest(root: Path = RAW) -> pd.DataFrame:
    return pd.read_csv(Path(root) / "manifest.csv")


def indices(split: str, root: Path = RAW) -> list[int]:
    m = manifest(root)
    return sorted(m.loc[m.split == split, "idx"].tolist())
