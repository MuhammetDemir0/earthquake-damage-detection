"""Uniform on-disk layout of experiment outputs, read back by aggregate.py.

runs/<experiment>/seed<k>/
    config.yaml           the exact configuration that produced the run
    metrics_<split>.json  Evaluator.report() + bootstrap CI + chosen threshold
    per_image_<split>.csv one row per image (pixel confusion and scores)
    preds_<split>.npz     binary predictions, key = "NNNN"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quakecd.eval.metrics import Evaluator, bootstrap_ci
from quakecd.paths import RUNS


def run_dir(experiment: str, seed: int) -> Path:
    d = RUNS / experiment / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(d: Path, cfg: dict) -> None:
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def save_eval(d: Path, split: str, ev: Evaluator, preds: dict[str, np.ndarray] | None = None,
              extra: dict | None = None) -> dict:
    rep = ev.report()
    lo, hi = bootstrap_ci(ev.per_image, "f1")
    rep["pixel"]["f1_ci95"] = [lo, hi]
    lo, hi = bootstrap_ci(ev.per_image, "iou")
    rep["pixel"]["iou_ci95"] = [lo, hi]
    if extra:
        rep.update(extra)
    (d / f"metrics_{split}.json").write_text(json.dumps(rep, indent=2))
    pd.DataFrame(ev.per_image).to_csv(d / f"per_image_{split}.csv", index=False)
    if preds:
        np.savez_compressed(d / f"preds_{split}.npz", **{k: v.astype(bool) for k, v in preds.items()})
    return rep


def summary_line(name: str, rep: dict) -> str:
    p, t = rep["pixel"], rep["tile"]
    return (f"{name:<28} pixel F1 {p['f1']:.4f} [{p['f1_ci95'][0]:.3f}, {p['f1_ci95'][1]:.3f}]  "
            f"IoU {p['iou']:.4f}  P {p['precision']:.3f}  R {p['recall']:.3f}  OA {p['oa']:.4f}  "
            f"| tile Acc {t['accuracy']:.4f} F1 {t['f1']:.4f}")
