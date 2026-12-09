"""Step 2a - edge-preserving denoising (course component: spatial filtering).

Median filtering removes salt-and-pepper / JPEG block noise; the bilateral filter then smooths
homogeneous roofs and roads while keeping building outlines sharp, so later gradient and texture
features respond to structure rather than sensor noise.
"""
from __future__ import annotations

import cv2
import numpy as np


def denoise(img: np.ndarray, median_ksize: int = 3, bilateral_d: int = 7,
            sigma_color: float = 40.0, sigma_space: float = 5.0) -> np.ndarray:
    out = cv2.medianBlur(img, median_ksize) if median_ksize > 1 else img
    if bilateral_d > 0:
        out = cv2.bilateralFilter(out, bilateral_d, sigma_color, sigma_space)
    return out


def denoise_pair(pre: np.ndarray, post: np.ndarray, **kw) -> tuple[np.ndarray, np.ndarray]:
    return denoise(pre, **kw), denoise(post, **kw)
