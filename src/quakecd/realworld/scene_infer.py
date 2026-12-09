"""Damage mapping on a full, unlabelled pre/post scene (e.g. a Maxar Open Data mosaic).

    python -m quakecd.realworld.scene_infer --scene islahiye --run runs/deep/seed0

Pipeline (every step is a classical DIP operation except the network forward pass):
 1. global co-registration: phase correlation on a 4x downsampled scene (coarse shift), refined by ECC
    (translation) on full-resolution central crops; the post image is warped onto the pre grid;
 2. local co-registration: inside every 512x512 window a second phase correlation removes the residual
    shift left by relief and different off-nadir angles (accepted only if the peak is clear and small);
 3. per-window radiometric alignment (histogram matching + CLAHE), exactly as in training;
 4. sliding-window inference (512 px windows, stride 384) with D4 test-time augmentation, blended with
    a cosine (Hann) weight so window borders do not leave seams;
 5. threshold tuned on the KATE-CD validation split + morphological post-processing;
works for the deep and the hybrid arm (quakecd.predict); outputs prob.tif (uint8, 0-255), mask.tif (uint8 0/1) with the scene georeference, and a registration log.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from tqdm import tqdm

from quakecd.predict import load_run, predict, shift_image
from quakecd.realworld.maxar import REALWORLD


def read_rgb(path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as s:
        return s.read().transpose(1, 2, 0), s.profile


def _gray(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def global_shift(pre: np.ndarray, post: np.ndarray, crop: int = 4096) -> dict:
    """Coarse phase correlation at 1/4 resolution, then ECC refinement on a central full-res crop."""
    f = 4
    a = cv2.resize(_gray(pre), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(_gray(post), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    dx, dy = dx * f, dy * f
    h, w = pre.shape[:2]
    y0, x0 = max(0, h // 2 - crop // 2), max(0, w // 2 - crop // 2)
    ca = _gray(pre[y0:y0 + crop, x0:x0 + crop])
    cb = _gray(post[y0:y0 + crop, x0:x0 + crop])
    warp = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    ok = True
    try:
        _, warp = cv2.findTransformECC(ca, cb, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        ok = False
    return {"phase_corr": [float(dx), float(dy)], "phase_response": float(resp),
            "ecc": [float(warp[0, 2]), float(warp[1, 2])], "ecc_converged": ok}


def run(scene: str, run_dir: Path, batch: int = 4, local_reg: bool = True) -> None:
    out = REALWORLD / scene / run_dir.parent.name
    out.mkdir(parents=True, exist_ok=True)
    pre, profile = read_rgb(REALWORLD / scene / "pre.tif")
    post, _ = read_rgb(REALWORLD / scene / "post.tif")
    valid = (pre.max(2) > 0) & (post.max(2) > 0)

    reg = global_shift(pre, post)
    post = shift_image(post, *reg["ecc"])
    print(f"global shift: phase corr {reg['phase_corr']}, ECC {reg['ecc']}", flush=True)

    model = load_run(run_dir)
    shifts: list = []
    prob = predict(model, pre, post, local_reg=local_reg, batch=batch, shift_log=shifts,
                   progress=lambda it: tqdm(it, desc="windows"))
    prob = np.where(valid, prob, 0)
    mask = model.binarise(prob) * valid

    prof = profile.copy()
    prof.update(count=1, dtype="uint8", nodata=None, photometric="MINISBLACK")
    with rasterio.open(out / "prob.tif", "w", **prof) as d:
        d.write((prob * 255).round().astype(np.uint8)[None])
    with rasterio.open(out / "mask.tif", "w", **prof) as d:
        d.write(mask.astype(np.uint8)[None])
    s = np.array(shifts, float) if shifts else np.zeros((0, 6))
    ok = s[:, 5] > 0
    log = {"run": str(run_dir), "threshold": model.threshold, "global": reg, "windows": len(s),
           "local_accepted": float(ok.mean()) if len(s) else 0.0,
           "local_shift_median_px": [float(np.median(s[ok, 2])), float(np.median(s[ok, 3]))] if ok.any() else None,
           "damaged_area_m2": float(mask.sum() * abs(profile["transform"].a) ** 2)}
    (out / "inference.json").write_text(json.dumps(log, indent=2))
    np.save(out / "local_shifts.npy", s)
    print(json.dumps(log, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--run", type=Path, required=True, help="runs/<experiment>/seed<k>")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--no-local-reg", action="store_true")
    a = ap.parse_args()
    run(a.scene, a.run, a.batch, not a.no_local_reg)


if __name__ == "__main__":
    main()
