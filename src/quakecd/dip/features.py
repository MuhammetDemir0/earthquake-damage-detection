"""Step 3 - dense change features (course component: feature extraction).

Every feature is a per-pixel map (H, W) computed from an aligned, denoised pre/post pair, so the same
stack can feed (a) Otsu thresholding, (b) a superpixel Random Forest and (c) the hybrid network as
extra input channels. The channel order is fixed by `CHANNELS` and is part of the cache contract.

Spectral change
  absdiff      |gray_post - gray_pre| / 255
  log_ratio    log((post + 1) / (pre + 1)), the standard ratio operator, robust to multiplicative
               illumination change (signed: <0 darker, >0 brighter after the event)
  cva_lab      change-vector magnitude in CIELAB (perceptual colour change)
Structural change
  sobel_change Sobel gradient magnitude, post - pre (signed: collapsed roofs lose straight edges,
               rubble adds fine edges)
  ssim_dissim  (1 - SSIM) / 2 with a 7x7 window (local structure dissimilarity)
  edge_change  local Canny edge density, post - pre
Texture change (Haralick GLCM and Ojala LBP, computed densely with box filters, see below)
  glcm_contrast_change, glcm_homogeneity_change, glcm_entropy_change   post - pre
  lbp_chi2     chi-square distance between local uniform-LBP histograms
Context
  shadow       union of the pre and post shadow masks (lets models discount shadow-induced change)

Dense GLCM: instead of looping a GLCM over every window (O(H*W) calls), we form the pixel pairs
(q(x), q(x + d)) once, and any window statistic that is a mean over pairs becomes a box filter:
contrast = box((qa - qb)^2), homogeneity = box(1 / (1 + (qa - qb)^2)); the full local co-occurrence
matrix needed for entropy is the box-filtered one-hot of the pair index (L*L maps). This is exact
for a symmetric GLCM over offsets {(0,1), (1,0)} and runs in milliseconds per image.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity

from quakecd.dip.shadow import shadow_mask

CHANNELS = (
    "absdiff", "log_ratio", "cva_lab",
    "sobel_change", "ssim_dissim", "edge_change",
    "glcm_contrast_change", "glcm_homogeneity_change", "glcm_entropy_change", "lbp_chi2",
    "shadow",
)

_OFFSETS = ((0, 1), (1, 0))
_EPS = 1e-6


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _box(x: np.ndarray, win: int) -> np.ndarray:
    return cv2.boxFilter(x.astype(np.float32), -1, (win, win), borderType=cv2.BORDER_REFLECT)


def _shift(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """x shifted so that out[y, x] = x[y + dy, x + dx], edges replicated."""
    h, w = x.shape
    p = cv2.copyMakeBorder(x, 0, dy, 0, dx, cv2.BORDER_REPLICATE)
    return p[dy:dy + h, dx:dx + w]


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def edge_density(gray: np.ndarray, win: int = 15, low: int = 50, high: int = 150) -> np.ndarray:
    return _box((cv2.Canny(gray, low, high) > 0), win)


def dense_glcm(gray: np.ndarray, levels: int = 8, win: int = 15) -> dict[str, np.ndarray]:
    """Per-pixel GLCM contrast, homogeneity and entropy over a win x win neighbourhood."""
    q = (gray.astype(np.int32) * levels) // 256
    contrast = np.zeros(q.shape, np.float32)
    homog = np.zeros(q.shape, np.float32)
    entropy = np.zeros(q.shape, np.float32)
    for dy, dx in _OFFSETS:
        qb = _shift(q, dy, dx)
        d2 = ((q - qb) ** 2).astype(np.float32)
        contrast += _box(d2, win)
        homog += _box(1.0 / (1.0 + d2), win)
        k_ab = q * levels + qb
        k_ba = qb * levels + q
        for c in range(levels * levels):
            p = 0.5 * (_box(k_ab == c, win) + _box(k_ba == c, win))
            entropy -= p * np.log2(p + _EPS)
    n = len(_OFFSETS)
    return {"contrast": contrast / n, "homogeneity": homog / n, "entropy": entropy / n}


def lbp_histograms(gray: np.ndarray, p: int = 8, r: int = 1, win: int = 15) -> np.ndarray:
    """Local histograms (P+2, H, W) of rotation-invariant uniform LBP codes."""
    codes = local_binary_pattern(gray, p, r, method="uniform").astype(np.int32)
    return np.stack([_box(codes == b, win) for b in range(p + 2)])


def chi2_distance(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum((h1 - h2) ** 2 / (h1 + h2 + _EPS), axis=0)


def change_features(pre: np.ndarray, post: np.ndarray, win: int = 15,
                    glcm_levels: int = 8) -> np.ndarray:
    """Stack of change features, float32 (len(CHANNELS), H, W). Inputs: aligned RGB uint8."""
    g0, g1 = _gray(pre), _gray(post)
    f0, f1 = g0.astype(np.float32), g1.astype(np.float32)

    absdiff = np.abs(f1 - f0) / 255.0
    log_ratio = cv2.blur(np.log((f1 + 1.0) / (f0 + 1.0)), (3, 3))
    lab0 = cv2.cvtColor(pre.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab1 = cv2.cvtColor(post.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    cva = np.sqrt(((lab1 - lab0) ** 2).sum(axis=2)) / 100.0

    sobel_change = sobel_magnitude(g1) - sobel_magnitude(g0)
    _, ssim_map = structural_similarity(g0, g1, win_size=7, data_range=255, full=True)
    ssim_dissim = (1.0 - ssim_map.astype(np.float32)) / 2.0
    edge_change = edge_density(g1, win) - edge_density(g0, win)

    t0, t1 = dense_glcm(g0, glcm_levels, win), dense_glcm(g1, glcm_levels, win)
    lbp = chi2_distance(lbp_histograms(g0, win=win), lbp_histograms(g1, win=win))

    shadow = np.maximum(shadow_mask(pre), shadow_mask(post)).astype(np.float32)

    stack = [
        absdiff, log_ratio, cva,
        sobel_change, ssim_dissim, edge_change,
        t1["contrast"] - t0["contrast"], t1["homogeneity"] - t0["homogeneity"],
        t1["entropy"] - t0["entropy"], lbp,
        shadow,
    ]
    out = np.stack(stack).astype(np.float32)
    assert out.shape[0] == len(CHANNELS)
    return out
