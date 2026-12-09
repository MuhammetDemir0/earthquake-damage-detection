"""Single source of truth for evaluation. Every model arm is scored with these functions.

Levels
  pixel   precision / recall / F1 / IoU of the damaged class, overall accuracy (OA) and Cohen's kappa,
          accumulated over the whole split (micro average, as in the KATE-CD paper)
  tile    each 128x128 tile is "damaged" if more than `tau` of its pixels are damaged; accuracy,
          precision, recall, F1 and the 2x2 confusion matrix
  object  connected components of the label; a damaged region counts as detected if some predicted
          component overlaps it with IoU >= 0.5
  area    absolute error of the damaged area per image in m^2 (given a ground sampling distance)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def _safe(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def scores_from_confusion(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    n = tp + fp + fn + tn
    p = _safe(tp, tp + fp)
    r = _safe(tp, tp + fn)
    oa = _safe(tp + tn, n)
    pe = _safe((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    return {
        "precision": p, "recall": r, "f1": _safe(2 * p * r, p + r),
        "iou": _safe(tp, tp + fp + fn), "oa": oa,
        "kappa": _safe(oa - pe, 1 - pe) if pe < 1 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def confusion(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int, int]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    return tp, fp, fn, p.size - tp - fp - fn


def tile_labels(mask: np.ndarray, tile: int = 128, tau: float = 0.0) -> np.ndarray:
    h, w = mask.shape
    t = mask[: h // tile * tile, : w // tile * tile].reshape(h // tile, tile, w // tile, tile)
    return (t.mean(axis=(1, 3)) > tau).ravel()


def object_detection(pred: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5,
                     min_area: int = 20) -> tuple[int, int]:
    """(detected, total) damaged regions of `gt`."""
    n_gt, lab_gt = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    n_pr, lab_pr = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    detected = total = 0
    for g in range(1, n_gt):
        region = lab_gt == g
        area = int(region.sum())
        if area < min_area:
            continue
        total += 1
        for p in np.unique(lab_pr[region]):
            if p == 0:
                continue
            comp = lab_pr == p
            inter = np.count_nonzero(comp & region)
            if inter / np.count_nonzero(comp | region) >= iou_thr:
                detected += 1
                break
    return detected, total


@dataclass
class Evaluator:
    """Accumulates predictions image by image, then reports all levels at once."""
    tile: int = 128
    tau: float = 0.0
    gsd_m: float = 0.5          # ground sampling distance (m / pixel); KATE-CD is 0.3-0.5 m
    pix: np.ndarray = field(default_factory=lambda: np.zeros(4, np.int64))
    til: np.ndarray = field(default_factory=lambda: np.zeros(4, np.int64))
    obj: np.ndarray = field(default_factory=lambda: np.zeros(2, np.int64))
    area_err: list = field(default_factory=list)
    per_image: list = field(default_factory=list)

    def update(self, pred: np.ndarray, gt: np.ndarray, key: str = "") -> None:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        c = confusion(pred, gt)
        self.pix += c
        self.til += confusion(tile_labels(pred, self.tile, self.tau), tile_labels(gt, self.tile, self.tau))
        self.obj += object_detection(pred, gt)
        px_area = self.gsd_m ** 2
        self.area_err.append(abs(int(pred.sum()) - int(gt.sum())) * px_area)
        self.per_image.append({"key": key, **scores_from_confusion(*c)})

    def report(self) -> dict:
        tile = scores_from_confusion(*self.til)
        return {
            "pixel": scores_from_confusion(*self.pix),
            "tile": {"accuracy": tile["oa"], **{k: tile[k] for k in ("precision", "recall", "f1", "kappa",
                                                                       "tp", "fp", "fn", "tn")},
                     "tile_size": self.tile, "tau": self.tau},
            "object": {"detected": int(self.obj[0]), "total": int(self.obj[1]),
                       "detection_rate": _safe(self.obj[0], self.obj[1])},
            "area": {"mae_m2": float(np.mean(self.area_err)) if self.area_err else 0.0,
                     "gsd_m": self.gsd_m},
            "n_images": len(self.per_image),
        }


def bootstrap_ci(per_image: list[dict], metric: str = "f1", n: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of the micro-averaged pixel metric, resampling images with replacement."""
    rng = np.random.default_rng(seed)
    conf = np.array([[d["tp"], d["fp"], d["fn"], d["tn"]] for d in per_image], np.int64)
    vals = []
    for _ in range(n):
        s = conf[rng.integers(0, len(conf), len(conf))].sum(axis=0)
        vals.append(scores_from_confusion(*s)[metric])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
