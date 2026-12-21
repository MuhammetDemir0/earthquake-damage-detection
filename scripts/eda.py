"""Exploratory analysis of KATE-CD: class balance, tile-level label statistics, sample pairs and
a step-by-step view of the DIP pipeline. Writes figures to report/figures/ and a summary JSON.

    python scripts/eda.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quakecd.data.io import load_pair, manifest
from quakecd.dip import features
from quakecd.dip.align import radiometric_align
from quakecd.dip.filters import denoise_pair
from quakecd.paths import FIGURES, SPLITS

TILE = 128
TAUS = (0.0, 0.01, 0.05)  # a tile is "damaged" if more than tau of its pixels are damaged


def tile_stats(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in m.itertuples():
        mask = load_pair(r.split, r.idx).mask
        h, w = mask.shape
        t = mask[: h // TILE * TILE, : w // TILE * TILE].reshape(h // TILE, TILE, w // TILE, TILE)
        frac = t.mean(axis=(1, 3)).ravel()
        for f in frac:
            rows.append(dict(split=r.split, idx=r.idx, frac=f))
    return pd.DataFrame(rows)


def overlay(img: np.ndarray, mask: np.ndarray, color=(255, 40, 40), alpha=0.45) -> np.ndarray:
    out = img.astype(np.float32).copy()
    out[mask > 0] = (1 - alpha) * out[mask > 0] + alpha * np.array(color, np.float32)
    return out.astype(np.uint8)


def fig_samples(m: pd.DataFrame, n: int = 6) -> None:
    test = m[(m.split == "train") & (m.damaged_frac > 0.02)].sample(n, random_state=0)
    fig, ax = plt.subplots(n, 3, figsize=(3.4, 1.18 * n))   # printed size, inches
    for i, r in enumerate(test.itertuples()):
        p = load_pair(r.split, r.idx)
        for j, (im, title) in enumerate(((p.pre, "pre-event"), (p.post, "post-event"),
                                          (overlay(p.post, p.mask), "damage label"))):
            ax[i, j].imshow(im)
            ax[i, j].set_axis_off()
            if i == 0:
                ax[i, j].set_title(title, fontsize=7, pad=2)
        ax[i, 0].text(8, 50, p.key, color="w", fontsize=5.5, backgroundcolor="k")
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.2)
    fig.savefig(FIGURES / "eda_samples.png", dpi=300)
    plt.close(fig)


def fig_dip_steps(split: str, idx: int) -> None:
    p = load_pair(split, idx)
    a1, b1 = radiometric_align(p.pre, p.post)
    a2, b2 = denoise_pair(a1, b1)
    f = features.change_features(a2, b2)
    panels = [(p.pre, "pre (raw)"), (p.post, "post (raw)"), (b1, "post: hist. match + CLAHE"),
              (b2, "post: median + bilateral"), (overlay(p.post, p.mask), "label")]
    for name in features.CHANNELS:
        panels.append((f[features.CHANNELS.index(name)], name))
    cols = 4
    rows = int(np.ceil(len(panels) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(5.4, 5.4 / cols * rows * 1.1))
    for a, (im, title) in zip(ax.ravel(), panels):
        if im.ndim == 2:
            lo, hi = np.percentile(im, (1, 99))
            a.imshow(im, cmap="RdBu_r" if lo < 0 < hi else "magma", vmin=lo, vmax=hi)
        else:
            a.imshow(im)
        a.set_title(title, fontsize=7, pad=2)
    for a in ax.ravel():
        a.set_axis_off()
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    fig.savefig(FIGURES / "dip_steps.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    m = manifest()
    t = tile_stats(m)

    summary = {"pairs": m.groupby("split").size().to_dict(),
               "image_sizes": m.groupby(["height", "width"]).size().rename("n").reset_index().to_dict("records"),
               "damaged_pixel_frac": m.groupby("split").damaged_frac.mean().round(4).to_dict(),
               "pairs_with_damage": m.groupby("split").damaged_frac.apply(lambda s: float((s > 0).mean())).round(3).to_dict(),
               "tiles_per_split": t.groupby("split").size().to_dict(),
               "tile_positive_rate": {f"tau={tau}": t.groupby("split").frac.apply(lambda s: float((s > tau).mean())).round(3).to_dict()
                                      for tau in TAUS},
               "duplicate_pre_images": int(m.pre_md5.duplicated().sum()),
               "duplicate_post_images": int(m.post_md5.duplicated().sum())}
    (FIGURES / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for s in SPLITS:
        ax[0].hist(m.loc[m.split == s, "damaged_frac"] * 100, bins=30, alpha=0.6, label=s)
        ax[1].hist(t.loc[(t.split == s) & (t.frac > 0), "frac"] * 100, bins=30, alpha=0.6, label=s)
    ax[0].set(xlabel="damaged pixels per pair (%)", ylabel="pairs", title="Pair-level damage share")
    ax[1].set(xlabel="damaged pixels per 128x128 tile (%)", ylabel="tiles", title="Non-empty tiles")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_class_balance.png", dpi=120)
    plt.close(fig)

    fig_samples(m)
    best = m[m.split == "train"].sort_values("damaged_frac").iloc[-len(m[m.split == "train"]) // 4]
    fig_dip_steps(best.split, int(best.idx))
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
