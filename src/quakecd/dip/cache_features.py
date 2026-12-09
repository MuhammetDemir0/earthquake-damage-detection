"""Compute the DIP outputs once and cache them, so every model arm reads identical inputs.

    python -m quakecd.dip.cache_features [--name default] [--no-align] [--workers 6]

For each pair it stores, under data/cache/<name>/<split>/NNNN.npz:
    feat      float16 (C, H, W) change-feature stack, channel order = features.CHANNELS
    segments  int32  (H, W)    SLIC superpixels of the aligned post image (labels 0..K-1)
    sp_color  float32 (K, 6)   mean CIELAB of each superpixel in the aligned pre and post image
and data/cache/<name>/stats.json with per-channel mean/std over the training split (used to
standardise the hybrid network's DIP channels) and the DipConfig that produced the cache.
A cache name per DipConfig makes ablations (e.g. no alignment) separate, reproducible inputs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.segmentation import slic
from tqdm import tqdm

from quakecd.data.io import indices, load_pair
from quakecd.dip import features, pipeline
from quakecd.paths import CACHE, SPLITS

SLIC_SEGMENTS = 700      # ~ 19x19 px superpixels on 512x512, i.e. building-part scale at 0.3-0.5 m
SLIC_COMPACTNESS = 12.0


def superpixels(img: np.ndarray, n_segments: int = SLIC_SEGMENTS,
                compactness: float = SLIC_COMPACTNESS) -> np.ndarray:
    """SLIC (Achanta et al., 2012) in CIELAB, labels 0..K-1."""
    seg = slic(img, n_segments=n_segments, compactness=compactness, start_label=0,
               convert2lab=True, enforce_connectivity=True)
    return seg.astype(np.int32)


def cache_dir(name: str):
    return CACHE / name


def _job(args):
    split, idx, cfg, name = args
    out = cache_dir(name) / split / f"{idx:04d}.npz"
    if out.exists():
        return
    p = load_pair(split, idx)
    a, b, f = pipeline.run(p.pre, p.post, cfg)
    seg = superpixels(b)
    # mean CIELAB colour of each superpixel before and after the event (6 numbers per segment)
    k = int(seg.max()) + 1
    cnt = np.maximum(np.bincount(seg.ravel(), minlength=k), 1)
    lab = [cv2.cvtColor(im, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64) for im in (a, b)]
    color = np.stack([np.bincount(seg.ravel(), weights=l[:, c], minlength=k) / cnt
                      for l in lab for c in range(3)], axis=1)
    np.savez_compressed(out, feat=f.astype(np.float16), segments=seg, sp_color=color.astype(np.float32))


def load_cached(split: str, idx: int, name: str = "default") -> tuple[np.ndarray, np.ndarray]:
    d = np.load(cache_dir(name) / split / f"{idx:04d}.npz")
    return d["feat"].astype(np.float32), d["segments"]


def load_stats(name: str = "default") -> dict:
    return json.loads((cache_dir(name) / "stats.json").read_text())


def build(name: str, cfg: pipeline.DipConfig, workers: int) -> None:
    jobs = []
    for split in SPLITS:
        (cache_dir(name) / split).mkdir(parents=True, exist_ok=True)
        jobs += [(split, i, cfg, name) for i in indices(split)]
    cv2.setNumThreads(1)
    with Pool(workers) as pool:
        list(tqdm(pool.imap_unordered(_job, jobs), total=len(jobs), desc=f"cache:{name}"))

    # per-channel statistics on the training split only (no leakage from val/test)
    s = np.zeros(len(features.CHANNELS))
    s2 = np.zeros(len(features.CHANNELS))
    n = 0
    for i in indices("train"):
        f, _ = load_cached("train", i, name)
        f = f.reshape(f.shape[0], -1).astype(np.float64)
        s += f.sum(1)
        s2 += (f ** 2).sum(1)
        n += f.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    stats = {"channels": list(features.CHANNELS), "mean": mean.tolist(), "std": std.tolist(),
             "dip_config": asdict(cfg), "slic": {"n_segments": SLIC_SEGMENTS,
                                                 "compactness": SLIC_COMPACTNESS}}
    (cache_dir(name) / "stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="default")
    ap.add_argument("--no-align", action="store_true", help="ablation: skip histogram matching and CLAHE")
    ap.add_argument("--no-denoise", action="store_true", help="ablation: skip median + bilateral")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = pipeline.DipConfig(hist_match=not a.no_align, clahe=not a.no_align, denoise=not a.no_denoise)
    build(a.name, cfg, a.workers)


if __name__ == "__main__":
    main()
