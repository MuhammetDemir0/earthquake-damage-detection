"""Step 2b - shadow detection (course components: colour-space conversion, intensity
transformation, thresholding, morphology).

Shadows move between acquisition dates (different sun elevation and azimuth) and are the main
source of false "change". In shadow, lightness is low while the blue share of the signal is high
(sky-light illumination). We combine both cues:

    score = (1 - L/255) * (1 + blue_ratio),  blue_ratio = B / (R + G + B)

threshold it with Otsu, and clean the mask with an opening (remove speckle) and a closing
(fill holes) using an elliptical structuring element.
"""
from __future__ import annotations

import cv2
import numpy as np


def shadow_score(img: np.ndarray) -> np.ndarray:
    """Continuous shadow likelihood in [0, ~2], float32 (H, W)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0].astype(np.float32) / 255.0
    rgb = img.astype(np.float32) + 1.0
    blue_ratio = rgb[..., 2] / rgb.sum(axis=2)
    return (1.0 - lightness) * (1.0 + blue_ratio)


def shadow_mask(img: np.ndarray, open_r: int = 2, close_r: int = 3,
                max_lightness: int = 110) -> np.ndarray:
    """Binary shadow mask (H, W) uint8 in {0, 1}.

    Otsu always splits the histogram in two, even in a scene with almost no shadow, so pixels must
    also be darker than `max_lightness` (CIELAB L on the 0-255 OpenCV scale).
    """
    s = shadow_score(img)
    s8 = cv2.normalize(s, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(s8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Hazy or low-sun images are dark overall, so a fixed lightness cap alone is not enough:
    # also require the pixel to be on the dark side of the image's own lightness histogram (Otsu on L).
    lightness = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0]
    l_otsu, _ = cv2.threshold(lightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m &= ((lightness <= l_otsu) & (lightness < max_lightness)).astype(np.uint8)  # Otsu: class 0 is <= t
    # Shadow is lit by blue sky-light only, so its blue share is above the image median;
    # this rejects dark but neutral/warm surfaces (asphalt, dark roofs, vegetation).
    rgb = img.astype(np.float32) + 1.0
    blue_ratio = rgb[..., 2] / rgb.sum(axis=2)
    m &= (blue_ratio > np.median(blue_ratio)).astype(np.uint8)
    if open_r:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(open_r))
    if close_r:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(close_r))
    return m


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
