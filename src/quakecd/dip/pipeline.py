"""The classical pre-processing chain shared by all model arms, configurable for ablations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quakecd.dip.align import radiometric_align
from quakecd.dip.features import change_features
from quakecd.dip.filters import denoise_pair


@dataclass(frozen=True)
class DipConfig:
    hist_match: bool = True
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    denoise: bool = True
    median_ksize: int = 3
    bilateral_d: int = 7
    feature_win: int = 15
    glcm_levels: int = 8


def preprocess_pair(pre: np.ndarray, post: np.ndarray,
                    cfg: DipConfig = DipConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Steps 1-2: radiometric alignment, then edge-preserving denoising."""
    pre, post = radiometric_align(pre, post, hist_match=cfg.hist_match, clahe=cfg.clahe,
                                  clip_limit=cfg.clahe_clip, tile_grid=cfg.clahe_tile)
    if cfg.denoise:
        pre, post = denoise_pair(pre, post, median_ksize=cfg.median_ksize,
                                 bilateral_d=cfg.bilateral_d)
    return pre, post


def run(pre: np.ndarray, post: np.ndarray, cfg: DipConfig = DipConfig()):
    """Steps 1-3. Returns (aligned pre, aligned post, feature stack)."""
    a, b = preprocess_pair(pre, post, cfg)
    return a, b, change_features(a, b, win=cfg.feature_win, glcm_levels=cfg.glcm_levels)
