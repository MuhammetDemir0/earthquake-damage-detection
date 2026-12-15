"""RQ4 - does the network look at the same evidence as the classical DIP features?

    python -m quakecd.eval.xai                    # test split, deep + hybrid
    python -m quakecd.eval.xai --figures-only     # redraw from runs/xai/

Four complementary views, all on the KATE-CD test split:
 1. Grad-CAM (Selvaraju et al., 2017) adapted to segmentation (Vinogradova et al., 2020): the score is
    the mean logit over the pixels the model itself predicts as damaged; the class-activation maps of
    the fused bi-temporal features at strides 8, 16 and 32 are averaged.
    -> localisation: share of CAM energy inside the (dilated) ground truth vs. the GT area share.
 2. Agreement with classical cues: per image Spearman rho between the CAM and each of the 11 DIP
    change channels (and the ground truth), at 128x128.  Computed for the deep arm, which never sees
    the DIP features: a positive rho means the network rediscovered that cue on its own.
 3. Hybrid arm, gradient x input on the DIP branch input: share of attribution per channel.
 4. Hybrid arm, channel occlusion: replace one standardised channel by its training mean (0) on every
    test image and measure the drop in pixel F1 (all available seeds) - a causal importance.
The channel rankings of 2-4 are compared with the Random-Forest impurity importance (Spearman).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

from quakecd.data.dataset import KateCD
from quakecd.dip.cache_features import load_cached
from quakecd.dip.features import CHANNELS
from quakecd.device import use_amp
from quakecd.eval.metrics import confusion, scores_from_confusion
from quakecd.paths import RUNS
from quakecd.predict import LoadedRun, load_run

OUT = RUNS / "xai"
CAM_LEVELS = (3, 4, 5)          # fused features at strides 8, 16, 32
CORR_RES = 128


def gradcam(run: LoadedRun, pre: torch.Tensor, post: torch.Tensor, dip: torch.Tensor | None = None,
            levels=CAM_LEVELS) -> dict:
    """Grad-CAM for one image (tensors with batch dim 1). Returns cam (H, W) in [0, 1], prob (H, W),
    the target mask and, for the hybrid arm, |grad x input| per DIP channel."""
    net = run.net
    acts: dict[int, torch.Tensor] = {}
    hooks = [net.fuse[l].register_forward_hook(lambda m, i, o, l=l: acts.__setitem__(l, o)) for l in levels]
    try:
        pre, post = pre.to(run.device), post.to(run.device)
        if dip is not None:
            dip = dip.to(run.device).requires_grad_(True)
        with torch.enable_grad():
            logits = net(pre, post, dip)
            for a in acts.values():
                a.retain_grad()
            prob = torch.sigmoid(logits)[0, 0]
            target = (prob >= run.threshold).float()
            if target.sum() < 1:            # nothing predicted: explain the most confident 1 % of pixels
                target = (prob >= torch.quantile(prob.flatten(), 0.99)).float()
            score = (logits[0, 0] * target).sum() / target.sum()
            net.zero_grad(set_to_none=True)
            score.backward()
    finally:
        for h in hooks:
            h.remove()
    h, w = prob.shape
    cams = []
    for l in levels:
        a, g = acts[l], acts[l].grad
        weights = g.mean((2, 3), keepdim=True)
        c = F.relu((weights * a).sum(1, keepdim=True))
        c = F.interpolate(c, (h, w), mode="bilinear", align_corners=False)[0, 0]
        cams.append(c / (c.max() + 1e-8))
    cam = torch.stack(cams).mean(0)
    out = {"cam": (cam / (cam.max() + 1e-8)).detach().cpu().numpy(),
           "prob": prob.detach().cpu().numpy(), "target": target.cpu().numpy().astype(bool)}
    if dip is not None:
        out["dip_attr"] = (dip.grad * dip).abs()[0].sum((1, 2)).detach().cpu().numpy()
    return out


def _small(x: np.ndarray) -> np.ndarray:
    return cv2.resize(x.astype(np.float32), (CORR_RES, CORR_RES), interpolation=cv2.INTER_AREA)


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def analyse_arm(exp: str, split: str = "test", seed: int = 0, keep: tuple[int, ...] = ()) -> tuple[pd.DataFrame, dict]:
    run = load_run(RUNS / exp / f"seed{seed}")
    ds = KateCD(split, train=False, crop=None, align=run.cfg["data"]["align"], dip=run.uses_dip,
                cache=run.cfg["data"].get("cache", "default"))
    rows, kept = [], {}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for i in range(len(ds)):
        it = ds[i]
        idx = int(it["idx"])
        r = gradcam(run, it["pre"][None], it["post"][None], it["dip"][None] if run.uses_dip else None)
        gt = it["mask"][0].numpy().astype(bool)
        cam = r["cam"]
        gt_d = cv2.dilate(gt.astype(np.uint8), kernel).astype(bool)
        row = {"idx": idx, "gt_share": float(gt_d.mean()),
               "cam_in_gt": float(cam[gt_d].sum() / (cam.sum() + 1e-8))}
        row["cam_gain"] = row["cam_in_gt"] / max(row["gt_share"], 1e-6)
        feat, _ = load_cached(split, idx)
        cs = _small(cam)
        row["rho_gt"] = _rho(cs, _small(gt))
        for c, name in enumerate(CHANNELS):
            row[f"rho_{name}"] = _rho(cs, _small(feat[c].astype(np.float32)))
        if "dip_attr" in r:
            share = r["dip_attr"] / (r["dip_attr"].sum() + 1e-12)
            for c, name in enumerate(CHANNELS):
                row[f"gxi_{name}"] = float(share[c])
        rows.append(row)
        if idx in keep:
            kept[idx] = {"cam": cam.astype(np.float16), "prob": r["prob"].astype(np.float16)}
    return pd.DataFrame(rows), kept


@torch.no_grad()
def occlusion(exp: str = "hybrid", split: str = "test", seed: int = 0) -> dict:
    """Pixel F1 with each DIP channel (and all of them) replaced by its training mean."""
    run = load_run(RUNS / exp / f"seed{seed}")
    ds = KateCD(split, train=False, crop=None, align=run.cfg["data"]["align"], dip=True,
                cache=run.cfg["data"].get("cache", "default"))
    items = [ds[i] for i in range(len(ds))]
    settings = {"none": []} | {name: [c] for c, name in enumerate(CHANNELS)} | {"all": list(range(len(CHANNELS)))}
    out = {}
    for tag, chans in settings.items():
        cm = np.zeros(4, np.int64)
        for it in items:
            dip = it["dip"][None].clone()
            dip[:, chans] = 0.0
            with torch.autocast(run.device, dtype=torch.float16, enabled=use_amp(run.device)):
                logit = run.net(it["pre"][None].to(run.device), it["post"][None].to(run.device), dip.to(run.device))
            prob = torch.sigmoid(logit.float())[0, 0].cpu().numpy()
            cm += np.array(confusion(run.binarise(prob), it["mask"][0].numpy().astype(bool)))
        out[tag] = scores_from_confusion(*cm)["f1"]
    return out


def rf_importance_per_channel(seed_dirs=None) -> pd.Series:
    seed_dirs = seed_dirs or sorted((RUNS / "classical_rf").glob("seed*"))
    tabs = [pd.read_csv(d / "importances.csv").set_index("feature")["importance"] for d in seed_dirs
            if (d / "importances.csv").exists()]
    imp = pd.concat(tabs, axis=1).mean(1)
    return pd.Series({c: sum(imp.get(f"{c}_{s}", 0.0) for s in ("mean", "std", "ctx")) for c in CHANNELS})


def summarise(per: dict[str, pd.DataFrame], occ: dict[int, dict]) -> dict:
    s: dict = {"split": "test", "cam_levels_stride": [2 ** l for l in CAM_LEVELS]}
    table = pd.DataFrame(index=list(CHANNELS))
    for exp, df in per.items():
        s[exp] = {"cam_in_gt_mean": float(df.cam_in_gt.mean()), "gt_share_mean": float(df.gt_share.mean()),
                  "cam_gain_median": float(df.cam_gain.median()), "rho_gt_mean": float(df.rho_gt.mean())}
        table[f"rho_cam_{exp}"] = [df[f"rho_{c}"].mean() for c in CHANNELS]
        if f"gxi_{CHANNELS[0]}" in df:
            table[f"gxi_share_{exp}"] = [df[f"gxi_{c}"].mean() for c in CHANNELS]
    if occ:
        base = np.array([o["none"] for o in occ.values()])
        drops = np.array([[o["none"] - o[c] for c in CHANNELS] for o in occ.values()])
        table["occlusion_dF1"] = drops.mean(0)
        table["occlusion_dF1_std"] = drops.std(0)
        s["occlusion"] = {"seeds": sorted(occ), "f1_no_tta": base.tolist(),
                          "f1_all_dip_removed": [o["all"] for o in occ.values()]}
    table["rf_importance"] = rf_importance_per_channel()
    s["channels"] = table.reset_index(names="channel").to_dict(orient="records")
    cols = [c for c in table.columns if not c.endswith("_std")]
    rk = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            rho, p = spearmanr(table[a], table[b])
            rk[f"{a} ~ {b}"] = {"rho": float(rho), "p": float(p)}
    s["ranking_agreement"] = rk
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--gallery", type=int, nargs="*", default=[24, 2, 8, 13])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.figures_only:
        per, maps = {}, {}
        for exp in ("deep", "hybrid"):
            df, kept = analyse_arm(exp, keep=tuple(a.gallery))
            df.to_csv(OUT / f"{exp}_per_image.csv", index=False)
            per[exp] = df
            np.savez_compressed(OUT / f"{exp}_maps.npz", **{f"{k:04d}_{n}": v for k, d in kept.items()
                                                             for n, v in d.items()})
            print(exp, "done", flush=True)
        occ = {s: occlusion("hybrid", seed=s) for s in range(3) if (RUNS / "hybrid" / f"seed{s}" / "best.pth").exists()}
        rep = summarise(per, occ)
        (OUT / "summary.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps({k: v for k, v in rep.items() if k != "channels"}, indent=2))
        print(pd.DataFrame(rep["channels"]).round(3).to_string(index=False))
    from quakecd.eval import xai_figures
    xai_figures.make_all(a.gallery)


if __name__ == "__main__":
    main()
