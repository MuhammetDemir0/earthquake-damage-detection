"""Recompute metrics from saved binary predictions (runs/*/seed*/preds_<split>.npz) without retraining,
e.g. after changing the tile definition. Also writes the tile-accuracy sensitivity to tau.

    python scripts/reevaluate.py --tau 0.01 [--split test] [--sweep]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from quakecd.data.io import load_pair
from quakecd.eval.metrics import Evaluator
from quakecd.eval.runs import save_eval
from quakecd.paths import FIGURES, RUNS


def evaluate_file(f, split: str, tile: int, tau: float, gsd: float) -> Evaluator:
    preds = np.load(f)
    ev = Evaluator(tile=tile, tau=tau, gsd_m=gsd)
    for key in sorted(preds.files):
        ev.update(preds[key], load_pair(split, int(key)).mask, key=key)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--gsd", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true", help="tile accuracy/F1 for tau in a range")
    a = ap.parse_args()
    rows = []
    for f in sorted(RUNS.glob(f"*/seed*/preds_{a.split}*.npz")):
        tag = f.stem.replace("preds_", "")                    # e.g. "test" or "test_post"
        d = f.parent
        old = d / f"metrics_{tag}.json"
        extra = {k: v for k, v in json.loads(old.read_text()).items() if k == "threshold"} if old.exists() else {}
        ev = evaluate_file(f, a.split, a.tile, a.tau, a.gsd)
        save_eval(d, tag, ev, extra=extra)
        if a.sweep:
            for tau in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
                t = evaluate_file(f, a.split, a.tile, tau, a.gsd).report()["tile"]
                rows.append({"experiment": d.parent.name, "seed": d.name, "metrics": tag, "tau": tau,
                             "tile_acc": t["accuracy"], "tile_f1": t["f1"]})
        print(f"re-evaluated {d.parent.name}/{d.name}/{tag}")
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(FIGURES / f"tile_tau_sweep_{a.split}.csv", index=False)
        print(df.groupby(["experiment", "metrics", "tau"])[["tile_acc", "tile_f1"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
