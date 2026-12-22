"""Collect runs/<experiment>/seed*/metrics_<split>.json into one results table.

    python -m quakecd.eval.aggregate [--split test] [--latex report/tables/results.tex]

Reports mean +- std over seeds for each experiment, next to the published KATE-CD baselines.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quakecd.paths import RUNS

# Nayir et al. (2025), KATE-CD benchmark. Values are read from the released checkpoint file names
# (github.com/cscrs/kate-cd, run script), most likely validation scores recorded during training.
# Their evaluate.py uses the same definition as ours (micro TP/FP/FN of the damaged class).
# Not checked against the full paper, which we could not access; the report says so.
PUBLISHED = {
    "ResNet-CD (Nayir et al., 2025)": {"pixel_f1": 0.2945, "pixel_iou": 0.1975, "pixel_oa": 0.9593},
    "effSAM-CD (Nayir et al., 2025)": {"pixel_f1": 0.3244, "pixel_iou": 0.2282, "pixel_oa": 0.9658},
    "SAM-CD (Nayir et al., 2025)": {"pixel_f1": 0.3555, "pixel_iou": 0.2507, "pixel_oa": 0.9668},
}

COLUMNS = {
    "pixel_f1": ("pixel", "f1"), "pixel_iou": ("pixel", "iou"), "pixel_precision": ("pixel", "precision"),
    "pixel_recall": ("pixel", "recall"), "pixel_kappa": ("pixel", "kappa"), "pixel_oa": ("pixel", "oa"),
    "tile_acc": ("tile", "accuracy"), "tile_f1": ("tile", "f1"),
    "object_det": ("object", "detection_rate"), "area_mae_m2": ("area", "mae_m2"),
}


def collect(split: str = "test") -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob(f"*/seed*/metrics_{split}.json")):
        rep = json.loads(f.read_text())
        row = {"experiment": f.parent.parent.name, "seed": f.parent.name}
        for col, (a, b) in COLUMNS.items():
            row[col] = rep[a][b]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("experiment")[list(COLUMNS)]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.sort_values("pixel_f1_mean")


def fmt(mean: float, std: float) -> str:
    return f"{100 * mean:.2f}" if np.isnan(std) or std == 0 else f"{100 * mean:.2f} ± {100 * std:.2f}"


def to_text(s: pd.DataFrame) -> pd.DataFrame:
    cols = ["pixel_f1", "pixel_iou", "pixel_precision", "pixel_recall", "pixel_oa", "tile_acc", "tile_f1"]
    t = pd.DataFrame({c: [fmt(m, sd) for m, sd in zip(s[f"{c}_mean"], s[f"{c}_std"])] for c in cols},
                     index=s.index)
    t["seeds"] = s["n_seeds"].values
    pub = pd.DataFrame({c: [fmt(v.get(c, np.nan), 0) if c in v else "–" for v in PUBLISHED.values()]
                        for c in cols}, index=list(PUBLISHED))
    pub["seeds"] = "–"
    return pd.concat([pub, t])


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--latex", type=Path)
    a = ap.parse_args()
    df = collect(a.split)
    if df.empty:
        raise SystemExit(f"no runs with metrics_{a.split}.json under {RUNS}")
    t = to_text(summarise(df))
    print(t.to_string())
    if a.latex:
        a.latex.parent.mkdir(parents=True, exist_ok=True)
        a.latex.write_text(t.to_latex(escape=True))


if __name__ == "__main__":
    main()
