"""Figures for the explainability analysis (reads runs/xai/, writes report/figures/xai_*.png)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quakecd.data.io import load_pair
from quakecd.dip.cache_features import load_cached
from quakecd.dip.features import CHANNELS
from quakecd.eval.xai import OUT
from quakecd.paths import FIGURES


def _overlay(img, heat, alpha=0.55, cmap="jet"):
    h = matplotlib.colormaps[cmap](np.clip(heat, 0, 1))[..., :3] * 255
    return ((1 - alpha) * img + alpha * h).astype(np.uint8)


def _contour(ax, mask, color="#00e5ff"):
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=0.9)


def gallery(ids):
    maps = {e: np.load(OUT / f"{e}_maps.npz") for e in ("deep", "hybrid")}
    deep = pd.read_csv(OUT / "deep_per_image.csv").set_index("idx")
    ids = [i for i in ids if f"{i:04d}_cam" in maps["deep"]]
    fig, ax = plt.subplots(len(ids), 5, figsize=(15, 3.1 * len(ids)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(ids):
        p = load_pair("test", i)
        feat, _ = load_cached("test", i)
        best = max(CHANNELS, key=lambda c: deep.loc[i, f"rho_{c}"])
        f = feat[CHANNELS.index(best)].astype(np.float32)
        lo, hi = np.percentile(f, (1, 99))
        panels = [(p.post, "post-event + label (cyan)"),
                  (_overlay(p.post, maps["deep"][f"{i:04d}_prob"].astype(np.float32), cmap="inferno"),
                   "deep: damage probability"),
                  (_overlay(p.post, maps["deep"][f"{i:04d}_cam"].astype(np.float32)),
                   f"deep Grad-CAM (in-label {deep.loc[i, 'cam_in_gt']:.0%})"),
                  (_overlay(p.post, maps["hybrid"][f"{i:04d}_cam"].astype(np.float32)), "hybrid Grad-CAM"),
                  ((matplotlib.colormaps["magma"](np.clip((f - lo) / (hi - lo + 1e-9), 0, 1))[..., :3] * 255).astype(np.uint8),
                   f"DIP '{best}' (rho={deep.loc[i, f'rho_{best}']:.2f})")]
        for c, (im, t) in enumerate(panels):
            ax[r, c].imshow(im)
            _contour(ax[r, c], p.mask)
            ax[r, c].set_axis_off()
            ax[r, c].set_title(f"test/{i:04d} · {t}" if c == 0 else t, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "xai_gallery.png", dpi=105)
    plt.close(fig)


def channel_panel():
    rep = json.loads((OUT / "summary.json").read_text())
    t = pd.DataFrame(rep["channels"]).set_index("channel").sort_values("rf_importance")
    panels = [("rf_importance", "Random Forest\nimpurity importance", None),
              ("rho_cam_deep", "Deep arm: Spearman rho\nGrad-CAM vs DIP channel", None),
              ("gxi_share_hybrid", "Hybrid arm: share of\n|gradient x input|", None),
              ("occlusion_dF1", "Hybrid arm: F1 drop when\nchannel is occluded", "occlusion_dF1_std")]
    panels = [p for p in panels if p[0] in t]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 4.2), sharey=True)
    y = np.arange(len(t))
    for a, (col, title, err) in zip(ax, panels):
        v = t[col].to_numpy()
        a.barh(y, v, xerr=t[err] if err else None, color=np.where(v >= 0, "#3b6fb6", "#c0504d"), height=0.65,
               error_kw=dict(lw=0.8, capsize=2))
        a.axvline(0, color="k", lw=0.6)
        a.set_title(title, fontsize=9)
        a.tick_params(labelsize=8)
        a.grid(axis="x", alpha=0.3)
    ax[0].set_yticks(y, t.index)
    rk = rep["ranking_agreement"]
    short = {"rho_cam_deep": "deep Grad-CAM", "rho_cam_hybrid": "hybrid Grad-CAM",
             "gxi_share_hybrid": "gradient x input", "occlusion_dF1": "occlusion"}
    note = ",  ".join(f"{short[k.split(' ~ ')[0]]} {v['rho']:+.2f} (p={v['p']:.2f})"
                      for k, v in rk.items() if k.endswith("~ rf_importance"))
    fig.suptitle("Which classical change cues matter? KATE-CD test, channels sorted by RF importance", fontsize=10)
    fig.text(0.5, 0.01, "Spearman rank agreement with the RF ranking:  " + note, ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "xai_channels.png", dpi=130)
    plt.close(fig)


def localisation():
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for exp, c in (("deep", "#3b6fb6"), ("hybrid", "#e08a2c")):
        d = pd.read_csv(OUT / f"{exp}_per_image.csv")
        ax.scatter(d.gt_share * 100, d.cam_in_gt * 100, s=18, color=c, alpha=0.8,
                   label=f"{exp} (median gain x{d.cam_gain.median():.1f})")
    m = 100
    ax.plot([0, m], [0, m], "k--", lw=0.8, label="no localisation (CAM = uniform)")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 100)
    ax.set_xlabel("labelled damage area, dilated (% of image)")
    ax.set_ylabel("Grad-CAM energy inside label (%)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Grad-CAM localisation, one point per test image", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "xai_localisation.png", dpi=130)
    plt.close(fig)


def make_all(ids):
    FIGURES.mkdir(parents=True, exist_ok=True)
    gallery(ids)
    channel_panel()
    localisation()
