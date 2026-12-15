"""Inference API shared by the demo, the scene study and any later tool.

    model = load_run("runs/deep/seed0")
    prob = predict(model, pre, post)            # any size, (H, W) float32 in [0, 1]
    mask = model.binarise(prob)                 # tuned threshold + morphological post-processing

Works for both arms: for the hybrid arm the DIP feature stack is computed per window with the same
DipConfig and standardised with the same training statistics as its cache.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from quakecd.data.dataset import MEAN, STD
from quakecd.dip import pipeline
from quakecd.dip.align import radiometric_align
from quakecd.dip.cache_features import load_stats
from quakecd.dip.classical import postprocess
from quakecd.dip.features import CHANNELS
from quakecd.device import default_device, use_amp
from quakecd.models.siamese_unet import SiameseUNet
from quakecd.paths import ROOT

WIN, STRIDE = 512, 384


@dataclass
class LoadedRun:
    net: SiameseUNet
    cfg: dict
    threshold: float
    device: str
    dip_mean: np.ndarray | None = None
    dip_std: np.ndarray | None = None
    dip_cfg: pipeline.DipConfig | None = None

    @property
    def uses_dip(self) -> bool:
        return self.dip_mean is not None

    def binarise(self, prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
        thr = self.threshold if threshold is None else threshold
        return postprocess(prob >= thr, **self.cfg["postprocess"])


def load_run(run_dir: str | Path, device: str | None = None) -> LoadedRun:
    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    device = device or default_device()
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    use_dip = bool(cfg["model"]["dip"])
    net = SiameseUNet(cfg["model"]["encoder"], weights=None, dip_channels=len(CHANNELS) if use_dip else 0)
    net.load_state_dict(torch.load(run_dir / "best.pth", map_location=device))
    net.to(device).eval()
    thr = json.loads((run_dir / "metrics_val.json").read_text())["threshold"]
    run = LoadedRun(net, cfg, float(thr), device)
    if use_dip:
        st = load_stats(cfg["data"]["cache"])
        run.dip_mean = np.array(st["mean"], np.float32)[:, None, None]
        run.dip_std = np.array(st["std"], np.float32)[:, None, None]
        run.dip_cfg = pipeline.DipConfig(**st["dip_config"])
    return run


def _rgb_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F))
    return dx, dy, resp


def shift_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Resample img so that out(x, y) = img(x + dx, y + dy): undoes a shift measured by phase_shift."""
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def prepare_window(run: LoadedRun, a: np.ndarray, b: np.ndarray, align: bool = True):
    """Tensors for one window: (pre, post, dip or None), with the arm's own pre-processing."""
    dip = None
    if run.uses_dip:
        # features are computed from the raw window with the cache's DipConfig (which aligns internally)
        _, _, f = pipeline.run(a, b, run.dip_cfg)
        dip = torch.from_numpy((f - run.dip_mean) / run.dip_std)
    if align and run.cfg["data"]["align"]:
        a, b = radiometric_align(a, b)
    return _rgb_tensor(a), _rgb_tensor(b), dip


@torch.no_grad()
def forward_tta(run: LoadedRun, pre: torch.Tensor, post: torch.Tensor, dip: torch.Tensor | None,
                tta: bool = True) -> np.ndarray:
    pre, post = pre.to(run.device), post.to(run.device)
    dip = dip.to(run.device) if dip is not None else None
    amp = use_amp(run.device)
    ops = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    p = 0
    for k, flip in ops:
        xs = [torch.rot90(t, k, (2, 3)) if t is not None else None for t in (pre, post, dip)]
        if flip:
            xs = [torch.flip(t, (3,)) if t is not None else None for t in xs]
        with torch.autocast(run.device, dtype=torch.float16, enabled=amp):
            y = torch.sigmoid(run.net(*xs).float())
        y = torch.flip(y, (3,)) if flip else y
        p = p + torch.rot90(y, -k, (2, 3))
    return (p / len(ops))[:, 0].cpu().numpy()


def windows(h: int, w: int, win: int = WIN, stride: int = STRIDE) -> list[tuple[int, int]]:
    ys = list(range(0, max(1, h - win) + 1, stride))
    xs = list(range(0, max(1, w - win) + 1, stride))
    if ys[-1] + win < h:
        ys.append(h - win)
    if xs[-1] + win < w:
        xs.append(w - win)
    return [(y, x) for y in ys for x in xs]


def blend_weight(n: int = WIN) -> np.ndarray:
    w = np.hanning(n).astype(np.float32) + 1e-3
    return np.outer(w, w)


def _pad_to(img: np.ndarray, h: int, w: int) -> np.ndarray:
    return cv2.copyMakeBorder(img, 0, max(0, h - img.shape[0]), 0, max(0, w - img.shape[1]), cv2.BORDER_REFLECT)


def predict(run: LoadedRun, pre: np.ndarray, post: np.ndarray, *, align: bool = True, local_reg: bool = True,
            tta: bool = True, batch: int = 4, progress=None, shift_log: list | None = None,
            max_shift: float = 8.0, min_resp: float = 0.08) -> np.ndarray:
    """Damage probability (H, W) for co-registered RGB uint8 images of any size >= 1 px.

    Images smaller than one window are reflect-padded. With `local_reg`, each window's post patch is
    re-aligned to the pre patch by phase correlation when the peak is clear and the shift is small.
    """
    h0, w0 = pre.shape[:2]
    if h0 < WIN or w0 < WIN:
        pre, post = _pad_to(pre, WIN, WIN), _pad_to(post, WIN, WIN)
    h, w = pre.shape[:2]
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    wt = blend_weight()
    wins = windows(h, w)
    steps = range(0, len(wins), batch)
    for i in (progress(steps) if progress else steps):
        chunk = wins[i:i + batch]
        tens = []
        for y, x in chunk:
            a, b = pre[y:y + WIN, x:x + WIN], post[y:y + WIN, x:x + WIN]
            if local_reg:
                dx, dy, resp = phase_shift(a, b)
                ok = resp >= min_resp and abs(dx) <= max_shift and abs(dy) <= max_shift
                if shift_log is not None:
                    shift_log.append([y, x, dx, dy, resp, ok])
                if ok:
                    b = shift_image(b, dx, dy)
            tens.append(prepare_window(run, a, b, align))
        pre_b = torch.stack([t[0] for t in tens])
        post_b = torch.stack([t[1] for t in tens])
        dip_b = torch.stack([t[2] for t in tens]) if run.uses_dip else None
        for (y, x), p in zip(chunk, forward_tta(run, pre_b, post_b, dip_b, tta)):
            acc[y:y + WIN, x:x + WIN] += p * wt
            wsum[y:y + WIN, x:x + WIN] += wt
    return (acc / np.maximum(wsum, 1e-6))[:h0, :w0]
