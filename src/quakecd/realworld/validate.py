"""Independent validation of a scene damage map against Copernicus EMS grading (EMSR648).

    python -m quakecd.realworld.validate --scene islahiye --experiment deep \
        --cems data/external/cems_emsr648/EMSR648_AOI10_GRA_MONIT02_r1_RTP01_v1

The CEMS product was produced by photo-interpretation of Pléiades images (07-09 Feb 2023), i.e. by
different analysts on a different sensor than our Maxar input, so agreement is a genuine external test.
Its unit is the building block (polygon), graded No visible damage / Possibly damaged / Damaged /
Destroyed. For every block we measure the share of its area our mask marks as damaged and the mean
damage probability, then report
  - ROC AUC for Destroyed vs No visible damage (what KATE-CD labels describe: collapse visible from
    above), for Damaged + Destroyed vs No visible damage, and with Possibly damaged merged in;
  - block-level precision / recall / F1 with a rule fixed before looking at the result:
    a block is predicted damaged if >= 10 % of its area is in our mask;
  - Spearman correlation between the ordinal grade and the predicted damaged share.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from quakecd.realworld.maxar import REALWORLD

GRADES = ["No visible damage", "Possibly damaged", "Damaged", "Destroyed"]
RULE_FRAC = 0.10


def block_stats(scene_dir: Path, exp: str, cems_dir: str) -> gpd.GeoDataFrame:
    with rasterio.open(scene_dir / exp / "prob.tif") as s:
        prob = s.read(1).astype(np.float32) / 255
        transform, crs, shape = s.transform, s.crs, s.shape
    with rasterio.open(scene_dir / exp / "mask.tif") as s:
        mask = s.read(1).astype(bool)
    b = gpd.read_file(glob.glob(f"{cems_dir}/*builtUpA*.shp")[0]).to_crs(crs)
    b = b[b.damage_gra.isin(GRADES)].reset_index(drop=True)
    ids = rasterize(((g, i + 1) for i, g in enumerate(b.geometry)), out_shape=shape, transform=transform,
                    fill=0, dtype="int32", all_touched=False)
    n = len(b) + 1
    area = np.bincount(ids.ravel(), minlength=n)
    b["pixels"] = area[1:]
    b["pred_frac"] = np.bincount(ids.ravel(), weights=mask.ravel(), minlength=n)[1:] / np.maximum(area[1:], 1)
    b["mean_prob"] = np.bincount(ids.ravel(), weights=prob.ravel(), minlength=n)[1:] / np.maximum(area[1:], 1)
    b["grade"] = b.damage_gra.map({g: i for i, g in enumerate(GRADES)})
    return b[b.pixels > 0].reset_index(drop=True)


def scores(b: gpd.GeoDataFrame) -> dict:
    out = {"blocks": int(len(b)), "per_grade": {}}
    for g, name in enumerate(GRADES):
        s = b[b.grade == g]
        out["per_grade"][name] = {"n": int(len(s)), "pred_frac_mean": float(s.pred_frac.mean()),
                                  "pred_frac_median": float(s.pred_frac.median()),
                                  "flagged_share": float((s.pred_frac >= RULE_FRAC).mean())}
    for tag, pos in (("destroyed_vs_none", [3]), ("damaged_destroyed_vs_none", [2, 3]),
                     ("any_damage_vs_none", [1, 2, 3])):
        s = b[b.grade.isin([0] + pos)]
        y = s.grade.isin(pos).to_numpy()
        pred = (s.pred_frac >= RULE_FRAC).to_numpy()
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        out[tag] = {"auc_pred_frac": float(roc_auc_score(y, s.pred_frac)),
                    "auc_mean_prob": float(roc_auc_score(y, s.mean_prob)),
                    "rule": f"pred_frac >= {RULE_FRAC}", "precision": p, "recall": r,
                    "f1": 2 * p * r / max(p + r, 1e-9), "tp": tp, "fp": fp, "fn": fn,
                    "tn": int((~pred & ~y).sum()), "n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    rho, pval = spearmanr(b.grade, b.pred_frac)
    out["spearman_grade_vs_pred_frac"] = {"rho": float(rho), "p": float(pval)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--experiment", default="deep")
    ap.add_argument("--cems", required=True)
    a = ap.parse_args()
    d = REALWORLD / a.scene
    b = block_stats(d, a.experiment, a.cems)
    rep = scores(b)
    (d / a.experiment / "validation_cems.json").write_text(json.dumps(rep, indent=2))
    b.to_file(d / a.experiment / "blocks_validated.gpkg", driver="GPKG")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
