"""Qualitative figures from saved runs.

    python scripts/make_figures.py --experiments classical_otsu classical_rf deep hybrid --n 5

prediction_gallery: rows = test images, columns = pre | post | label | one TP/FP/FN overlay per
experiment (green = true positive, red = false positive, blue = missed damage).
Images are chosen deterministically: spread across the range of damaged area.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quakecd.data.io import load_pair, manifest
from quakecd.paths import FIGURES, RUNS

TP, FP, FN = np.array([40, 200, 70]), np.array([230, 40, 40]), np.array([40, 110, 255])


def error_overlay(img: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = img.astype(np.float32).copy()
    p, g = pred.astype(bool), gt.astype(bool)
    for m, c in ((p & g, TP), (p & ~g, FP), (~p & g, FN)):
        out[m] = (1 - alpha) * out[m] + alpha * c
    return out.astype(np.uint8)


def _f1(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = np.count_nonzero(p & g)
    d = p.sum() + g.sum()
    return 2 * tp / d if d else 1.0


LABELS = {"classical_otsu": "Otsu", "classical_rf": "RF", "deep": "Deep", "hybrid": "Hybrid"}


def prediction_gallery(experiments: list[str], n: int, seed: int, out_name: str) -> None:
    preds = {e: np.load(RUNS / e / f"seed{seed}" / "preds_test.npz") for e in experiments}
    m = manifest()
    test = m[m.split == "test"].sort_values("damaged_frac")
    pick = test.iloc[np.linspace(len(test) * 0.3, len(test) - 1, n).astype(int)].idx.tolist()
    cols = 3 + len(experiments)
    w = 6.5                                   # printed width in inches (report text width)
    fig, ax = plt.subplots(n, cols, figsize=(w, w / cols * n * 1.12))
    for r, idx in enumerate(pick):
        p = load_pair("test", idx)
        key = f"{idx:04d}"
        panels = [(p.pre, "pre"), (p.post, "post"),
                  (error_overlay(p.post, p.mask, p.mask), "label")]
        for e in experiments:
            pr = preds[e][key]
            panels.append((error_overlay(p.post, pr, p.mask), f"{LABELS.get(e, e)} · F1 {_f1(pr, p.mask):.2f}"))
        for c, (im, title) in enumerate(panels):
            ax[r, c].imshow(im)
            ax[r, c].set_axis_off()
            ax[r, c].set_title(title if r == 0 or c >= 3 else "", fontsize=6.5, pad=2)
        ax[r, 0].text(8, 60, f"test/{key}", color="w", fontsize=6, backgroundcolor="k")
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    fig.savefig(FIGURES / out_name, dpi=300)
    plt.close(fig)


def rf_importance(seed: int = 0, top: int = 15) -> None:
    f = RUNS / "classical_rf" / f"seed{seed}" / "importances.csv"
    if not f.exists():
        return
    imp = pd.read_csv(f).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.32 * top + 0.8))
    ax.barh(imp.feature, imp.importance, color="#4c72b0")
    ax.set_xlabel("mean decrease in impurity")
    ax.set_title("Random Forest: most informative DIP cues")
    fig.tight_layout()
    fig.savefig(FIGURES / "rf_importance.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=["classical_otsu", "classical_rf"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gallery_test.png")
    a = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    exps = [e for e in a.experiments if (RUNS / e / f"seed{a.seed}" / "preds_test.npz").exists()]
    prediction_gallery(exps, a.n, a.seed, a.out)
    rf_importance(a.seed)
    print("written:", FIGURES / a.out)


if __name__ == "__main__":
    main()
