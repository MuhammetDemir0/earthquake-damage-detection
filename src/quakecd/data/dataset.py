"""PyTorch dataset for the deep and hybrid arms.

Each item is a dict of tensors:
    pre, post  float32 (3, S, S), ImageNet-normalised RGB
    mask       float32 (1, S, S) in {0, 1}
    dip        float32 (C, S, S), train-standardised DIP features   (only if dip=True)
Geometric augmentation (random crop + the 8 symmetries of the square, D4) is applied identically to
every array; photometric jitter is applied independently to pre and post, which mimics the
sensor / season differences the radiometric alignment is meant to remove.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from quakecd.data.io import indices, load_pair
from quakecd.dip.align import radiometric_align
from quakecd.dip.cache_features import load_cached, load_stats
from quakecd.paths import RAW

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor_rgb(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def d4(arr: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Apply one of the 8 square symmetries to an (..., H, W) array."""
    out = np.rot90(arr, k, axes=(-2, -1))
    return out[..., ::-1] if flip else out


def jitter(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    a = 1 + rng.uniform(-strength, strength)              # contrast
    b = rng.uniform(-strength, strength) * 255 * 0.5      # brightness
    g = 1 + rng.uniform(-strength, strength, 3) * 0.5     # per-channel gain (colour cast)
    return np.clip(img.astype(np.float32) * a * g + b, 0, 255).astype(np.uint8)


class KateCD(Dataset):
    def __init__(self, split: str, *, train: bool, crop: int | None = 256, align: bool = True,
                 dip: bool = False, cache: str = "default", jitter_strength: float = 0.2,
                 fraction: float = 1.0, seed: int = 0, root=None):
        self.split, self.train, self.crop = split, train, crop
        self.align, self.use_dip, self.cache = align, dip, cache
        self.jitter_strength = jitter_strength
        self.root = RAW if root is None else root   # another folder with the data/raw layout, e.g. data/medbfs
        if dip and self.root != RAW:
            raise ValueError("cached DIP features exist only for KATE-CD; use the deep arm for other data")
        ids = indices(split, self.root)
        if fraction < 1.0:   # RQ2 data-efficiency study: a fixed random subset of the training pairs
            ids = sorted(np.random.default_rng(seed).choice(ids, int(round(fraction * len(ids))), replace=False))
        self.ids = list(ids)
        if dip:
            st = load_stats(cache)
            self.dmean = np.array(st["mean"], np.float32)[:, None, None]
            self.dstd = np.array(st["std"], np.float32)[:, None, None]
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        idx = self.ids[i]
        p = load_pair(self.split, idx, self.root)
        pre, post, mask = p.pre, p.post, p.mask
        if self.train and self.jitter_strength:
            pre, post = jitter(pre, self.rng, self.jitter_strength), jitter(post, self.rng, self.jitter_strength)
        if self.align:
            pre, post = radiometric_align(pre, post)
        arrays = [pre.transpose(2, 0, 1), post.transpose(2, 0, 1), mask[None]]
        if self.use_dip:
            f, _ = load_cached(self.split, idx, self.cache)
            arrays.append((f - self.dmean) / self.dstd)
        if self.train:
            h, w = mask.shape
            if self.crop and self.crop < h:
                y, x = self.rng.integers(0, h - self.crop + 1), self.rng.integers(0, w - self.crop + 1)
                arrays = [a[:, y:y + self.crop, x:x + self.crop] for a in arrays]
            k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
            arrays = [d4(a, k, flip) for a in arrays]
        item = {
            "pre": to_tensor_rgb(np.ascontiguousarray(arrays[0].transpose(1, 2, 0))),
            "post": to_tensor_rgb(np.ascontiguousarray(arrays[1].transpose(1, 2, 0))),
            "mask": torch.from_numpy(np.ascontiguousarray(arrays[2]).astype(np.float32)),
            "idx": idx,
        }
        if self.use_dip:
            item["dip"] = torch.from_numpy(np.ascontiguousarray(arrays[3]).astype(np.float32))
        return item


def worker_init(worker_id: int) -> None:
    """Give every DataLoader worker its own RNG stream (otherwise all workers repeat the same crops)."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    ds.rng = np.random.default_rng([torch.initial_seed() % 2**32, worker_id])
