"""Step 4 - classical change maps (course components: segmentation, morphological processing).

`otsu_change_map`  unsupervised: fuse a few change features into one magnitude, threshold it with
                   Otsu's method per image, suppress shadow, clean with morphology.
`postprocess`      shared by every arm (classical, deep, hybrid): opening removes isolated false
                   alarms narrower than a building part, closing fills holes inside collapsed
                   footprints, and an area filter on connected components drops blobs smaller than
                   `min_area` pixels (64 px = 16 m^2 at 0.5 m, smaller than any building).
"""
from __future__ import annotations

import cv2
import numpy as np

from quakecd.dip.features import CHANNELS

DEFAULT_FUSION = ("cva_lab", "ssim_dissim", "lbp_chi2")


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab].astype(np.uint8)


def postprocess(mask: np.ndarray, open_r: int = 2, close_r: int = 4, min_area: int = 64) -> np.ndarray:
    m = mask.astype(np.uint8)
    if open_r:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(open_r))
    if close_r:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(close_r))
    if min_area:
        m = remove_small(m, min_area)
    return m


def change_magnitude(feat: np.ndarray, channels=DEFAULT_FUSION, blur: int = 5) -> np.ndarray:
    """Mean of per-image robust-normalised |feature| maps, in [0, 1]."""
    acc = np.zeros(feat.shape[1:], np.float32)
    for name in channels:
        x = np.abs(feat[CHANNELS.index(name)])
        acc += np.clip(x / (np.percentile(x, 99) + 1e-6), 0, 1)
    acc /= len(channels)
    return cv2.GaussianBlur(acc, (blur, blur), 0) if blur else acc


def otsu_change_map(feat: np.ndarray, channels=DEFAULT_FUSION, use_shadow: bool = True,
                    **post) -> np.ndarray:
    mag = change_magnitude(feat, channels)
    m8 = (mag * 255).astype(np.uint8)
    _, m = cv2.threshold(m8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if use_shadow:
        m[feat[CHANNELS.index("shadow")] > 0.5] = 0
    return postprocess(m, **post)
