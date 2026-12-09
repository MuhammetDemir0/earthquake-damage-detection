"""Classical ML arm: a Random Forest (Breiman, 2001) that classifies SLIC superpixels.

Each superpixel is described by interpretable DIP numbers only:
  - mean and std of every change-feature channel inside the superpixel           (2 x 11)
  - mean of every channel in a 45x45 neighbourhood (context: is the block damaged?) (11)
  - mean CIELAB colour before and after the event, and their difference             (9)
  - log superpixel area                                                             (1)
A superpixel is labelled damaged if at least half of its pixels are damaged. The forest's
impurity-based importances tell us which DIP cues carry the damage signal (RQ4).
"""
from __future__ import annotations

import cv2
import numpy as np

from quakecd.dip.features import CHANNELS

CONTEXT_WIN = 45


def feature_names() -> list[str]:
    names = [f"{c}_mean" for c in CHANNELS] + [f"{c}_std" for c in CHANNELS]
    names += [f"{c}_ctx" for c in CHANNELS]
    names += [f"{t}_{c}" for t in ("pre", "post", "delta") for c in ("L", "a", "b")]
    return names + ["log_area"]


def superpixel_table(feat: np.ndarray, seg: np.ndarray, sp_color: np.ndarray) -> np.ndarray:
    """(K, n_features) float32 for one image."""
    s = seg.ravel()
    k = int(s.max()) + 1
    cnt = np.bincount(s, minlength=k).astype(np.float64)
    safe = np.maximum(cnt, 1)
    flat = feat.reshape(feat.shape[0], -1).astype(np.float64)
    mean = np.stack([np.bincount(s, weights=c, minlength=k) for c in flat], 1) / safe[:, None]
    sq = np.stack([np.bincount(s, weights=c * c, minlength=k) for c in flat], 1) / safe[:, None]
    std = np.sqrt(np.maximum(sq - mean ** 2, 0))
    ctx_maps = [cv2.boxFilter(f, -1, (CONTEXT_WIN, CONTEXT_WIN), borderType=cv2.BORDER_REFLECT).ravel()
                for f in feat.astype(np.float32)]
    ctx = np.stack([np.bincount(s, weights=c, minlength=k) for c in ctx_maps], 1) / safe[:, None]
    color = np.concatenate([sp_color, sp_color[:, 3:] - sp_color[:, :3]], axis=1)
    x = np.concatenate([mean, std, ctx, color, np.log(safe)[:, None]], axis=1)
    return x.astype(np.float32)


def superpixel_labels(mask: np.ndarray, seg: np.ndarray, min_frac: float = 0.5) -> np.ndarray:
    s = seg.ravel()
    k = int(s.max()) + 1
    frac = np.bincount(s, weights=mask.ravel().astype(np.float64), minlength=k) / \
        np.maximum(np.bincount(s, minlength=k), 1)
    return (frac >= min_frac).astype(np.uint8)


def paint(values: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Broadcast one value per superpixel back to the pixel grid."""
    return values[seg]
