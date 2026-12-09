"""Step 1 - radiometric and geometric alignment of a pre/post pair.

Course components: histogram operations, colour-space conversion, intensity transformation.

Pre- and post-event images come from different sensors (Maxar WorldView, Airbus Pleiades), dates,
seasons and sun angles. Without alignment, a global brightness or colour shift looks like "change"
to any differencing method. We therefore
  1. match the histogram of each post-image channel to the pre image (removes global radiometric shift),
  2. equalise local contrast with CLAHE on the L channel of CIELAB (keeps hue, boosts texture in
     shadowed / hazy regions) and apply the same operation to both dates,
  3. optionally estimate a residual translation (phase correlation) or Euclidean warp (ECC); KATE-CD
     pairs are already co-registered, so this is used for the raw Maxar scenes (realworld/).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.exposure import match_histograms


def histogram_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-channel histogram specification of `src` (H,W,3 uint8) onto `ref`."""
    out = match_histograms(src, ref, channel_axis=-1)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def clahe_lab(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE on the lightness channel of CIELAB; a/b (chroma) are left untouched."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def phase_correlation_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """Sub-pixel translation (dx, dy) of `mov` relative to `ref`, and the correlation peak response."""
    a = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(mov, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, win)
    return dx, dy, response


def register_ecc(ref: np.ndarray, mov: np.ndarray, motion: int = cv2.MOTION_EUCLIDEAN,
                 iterations: int = 200, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Warp `mov` onto `ref` with the ECC criterion (Evangelidis & Psarakis, 2008).

    Returns the warped image and the 2x3 warp matrix. Initialised from phase correlation so that
    ECC only has to refine a small residual.
    """
    dx, dy, _ = phase_correlation_shift(ref, mov)
    warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    a = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(mov, cv2.COLOR_RGB2GRAY)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, motion, criteria, None, 5)
    except cv2.error:
        pass  # keep the phase-correlation estimate if ECC does not converge
    h, w = ref.shape[:2]
    out = cv2.warpAffine(mov, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REFLECT)
    return out, warp


def radiometric_align(pre: np.ndarray, post: np.ndarray, *, hist_match: bool = True,
                      clahe: bool = True, clip_limit: float = 2.0,
                      tile_grid: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Full step-1 pipeline used by both the classical and the deep branches."""
    if hist_match:
        post = histogram_match(post, pre)
    if clahe:
        pre = clahe_lab(pre, clip_limit, tile_grid)
        post = clahe_lab(post, clip_limit, tile_grid)
    return pre, post
