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
outputs prob.tif (uint8, 0-255), mask.tif (uint8 0/1) with the scene georeference, and a registration log.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
import yaml
from tqdm import tqdm

from quakecd.data.dataset import MEAN, STD
from quakecd.dip.align import radiometric_align
from quakecd.dip.classical import postprocess
from quakecd.models.siamese_unet import SiameseUNet
from quakecd.realworld.maxar import REALWORLD

WIN, STRIDE = 512, 384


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


def apply_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def local_shift(a: np.ndarray, b: np.ndarray, max_shift: float = 8.0, min_resp: float = 0.08):
    ga, gb = _gray(a).astype(np.float32), _gray(b).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F))
    ok = resp >= min_resp and abs(dx) <= max_shift and abs(dy) <= max_shift
    return (dx, dy, resp, ok)


def blend_weight(n: int = WIN) -> np.ndarray:
    w = np.hanning(n).astype(np.float32) + 1e-3
    return np.outer(w, w)


def _to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())


@torch.no_grad()
def predict_batch(model, pre_b: torch.Tensor, post_b: torch.Tensor) -> np.ndarray:
    p = 0
    for k in range(4):
        for flip in (False, True):
            a, b = torch.rot90(pre_b, k, (2, 3)), torch.rot90(post_b, k, (2, 3))
            if flip:
                a, b = torch.flip(a, (3,)), torch.flip(b, (3,))
            with torch.autocast("cuda", dtype=torch.float16):
                y = torch.sigmoid(model(a, b).float())
            y = torch.flip(y, (3,)) if flip else y
            p = p + torch.rot90(y, -k, (2, 3))
    return (p / 8)[:, 0].cpu().numpy()


def windows(h: int, w: int):
    ys = list(range(0, max(1, h - WIN) + 1, STRIDE))
    xs = list(range(0, max(1, w - WIN) + 1, STRIDE))
    if ys[-1] + WIN < h:
        ys.append(h - WIN)
    if xs[-1] + WIN < w:
        xs.append(w - WIN)
    return [(y, x) for y in ys for x in xs]


def run(scene: str, run_dir: Path, batch: int = 4, local_reg: bool = True) -> None:
    out = REALWORLD / scene / run_dir.parent.name
    out.mkdir(parents=True, exist_ok=True)
    pre, profile = read_rgb(REALWORLD / scene / "pre.tif")
    post, _ = read_rgb(REALWORLD / scene / "post.tif")
    valid = (pre.max(2) > 0) & (post.max(2) > 0)

    reg = global_shift(pre, post)
    dx, dy = reg["ecc"]
    post = apply_shift(post, dx, dy)
    print(f"global shift: phase corr {reg['phase_corr']}, ECC {reg['ecc']}", flush=True)

    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    thr = json.loads((run_dir / "metrics_val.json").read_text())["threshold"]
    if cfg["model"]["dip"]:
        raise SystemExit("scene inference currently supports the RGB (deep) arm only")
    model = SiameseUNet(cfg["model"]["encoder"], weights=None).cuda().eval()
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location="cuda"))

    h, w = pre.shape[:2]
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    wt = blend_weight()
    shifts = []
    wins = windows(h, w)
    for i in tqdm(range(0, len(wins), batch), desc="windows"):
        chunk = wins[i:i + batch]
        a_list, b_list = [], []
        for (y, x) in chunk:
            a, b = pre[y:y + WIN, x:x + WIN], post[y:y + WIN, x:x + WIN]
            if local_reg:
                sx, sy, resp, ok = local_shift(a, b)
                shifts.append([y, x, sx, sy, resp, ok])
                if ok:
                    b = apply_shift(b, sx, sy)
            a, b = radiometric_align(a, b)
            a_list.append(_to_tensor(a))
            b_list.append(_to_tensor(b))
        probs = predict_batch(model, torch.stack(a_list).cuda(), torch.stack(b_list).cuda())
        for (y, x), p in zip(chunk, probs):
            acc[y:y + WIN, x:x + WIN] += p * wt
            wsum[y:y + WIN, x:x + WIN] += wt
    prob = np.where(valid, acc / np.maximum(wsum, 1e-6), 0)
    mask = postprocess(prob >= thr, **cfg["postprocess"]) * valid

    prof = profile.copy()
    prof.update(count=1, dtype="uint8", nodata=None, photometric="MINISBLACK")
    with rasterio.open(out / "prob.tif", "w", **prof) as d:
        d.write((prob * 255).round().astype(np.uint8)[None])
    with rasterio.open(out / "mask.tif", "w", **prof) as d:
        d.write(mask.astype(np.uint8)[None])
    s = np.array([r[2:5] + [r[5]] for r in shifts], float) if shifts else np.zeros((0, 4))
    log = {"run": str(run_dir), "threshold": thr, "global": reg, "windows": len(wins),
           "local_accepted": float(s[:, 3].mean()) if len(s) else 0.0,
           "local_shift_median_px": [float(np.median(s[s[:, 3] > 0, 0])), float(np.median(s[s[:, 3] > 0, 1]))]
           if len(s) and s[:, 3].any() else None,
           "damaged_area_m2": float(mask.sum() * abs(profile["transform"].a) ** 2)}
    (out / "inference.json").write_text(json.dumps(log, indent=2))
    np.save(out / "local_shifts.npy", np.array(shifts, float))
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
