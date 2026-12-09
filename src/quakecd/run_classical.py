"""Classical arms (RQ1): unsupervised Otsu change map and the superpixel Random Forest.

    python -m quakecd.run_classical --config configs/classical.yaml

Both arms read the same cached DIP features as the hybrid network, are scored by the same
Evaluator, and write to runs/<experiment>/seed<k>/ (see eval/runs.py).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

from quakecd.data.io import indices, load_pair
from quakecd.dip.cache_features import cache_dir, load_cached
from quakecd.dip.classical import otsu_change_map, postprocess
from quakecd.eval.metrics import Evaluator
from quakecd.eval.runs import run_dir, save_config, save_eval, summary_line
from quakecd.models import rf_superpixel as rf


def _evaluator(cfg) -> Evaluator:
    e = cfg["eval"]
    return Evaluator(tile=e["tile"], tau=e["tau"], gsd_m=e["gsd_m"])


def run_otsu(cfg: dict) -> None:
    c = cfg["otsu"]
    d = run_dir(c["experiment"], 0)
    save_config(d, cfg)
    for split in ("val", "test"):
        ev, preds = _evaluator(cfg), {}
        for i in indices(split):
            feat, _ = load_cached(split, i, cfg["cache"])
            pred = otsu_change_map(feat, channels=tuple(c["channels"]), use_shadow=c["use_shadow"],
                                   **cfg["postprocess"])
            ev.update(pred, load_pair(split, i).mask, key=f"{i:04d}")
            preds[f"{i:04d}"] = pred
        rep = save_eval(d, split, ev, preds if split == "test" else None)
        print(summary_line(f"otsu/{split}", rep))


def _table(split: str, cache: str):
    xs, ys, segs = [], [], {}
    for i in indices(split):
        d = np.load(cache_dir(cache) / split / f"{i:04d}.npz")
        seg = d["segments"]
        xs.append(rf.superpixel_table(d["feat"].astype(np.float32), seg, d["sp_color"]))
        ys.append(rf.superpixel_labels(load_pair(split, i).mask, seg))
        segs[i] = seg
    return xs, ys, segs


def _predict_maps(model, xs, segs) -> dict[int, np.ndarray]:
    return {i: rf.paint(model.predict_proba(x)[:, 1], segs[i]) for x, i in zip(xs, segs)}


def _score(prob_maps, masks, thr, cfg) -> tuple[Evaluator, dict]:
    ev, preds = _evaluator(cfg), {}
    for i, p in prob_maps.items():
        pred = postprocess(p >= thr, **cfg["postprocess"])
        ev.update(pred, masks[i], key=f"{i:04d}")
        preds[f"{i:04d}"] = pred
    return ev, preds


def run_rf(cfg: dict) -> None:
    c = cfg["rf"]
    cache = cfg["cache"]
    print("building superpixel tables ...")
    tables = {s: _table(s, cache) for s in ("train", "val", "test")}
    masks = {s: {i: load_pair(s, i).mask for i in indices(s)} for s in ("val", "test")}
    xtr = np.concatenate(tables["train"][0])
    ytr = np.concatenate(tables["train"][1])
    print(f"train superpixels: {len(ytr)}  damaged: {ytr.mean():.3%}")

    for seed in cfg["seeds"]:
        d = run_dir(c["experiment"], seed)
        save_config(d, cfg)
        model = RandomForestClassifier(n_estimators=c["n_estimators"], min_samples_leaf=c["min_samples_leaf"],
                                       max_features=c["max_features"], class_weight="balanced_subsample",
                                       n_jobs=-1, random_state=seed)
        model.fit(xtr, ytr)
        val_maps = _predict_maps(model, tables["val"][0], tables["val"][2])
        grid = np.arange(0.05, 0.91, 0.05)
        f1s = [_score(val_maps, masks["val"], t, cfg)[0].report()["pixel"]["f1"] for t in grid]
        thr = float(grid[int(np.argmax(f1s))])
        ev, _ = _score(val_maps, masks["val"], thr, cfg)
        print(summary_line(f"rf/seed{seed}/val thr={thr:.2f}", save_eval(d, "val", ev, extra={"threshold": thr})))
        test_maps = _predict_maps(model, tables["test"][0], tables["test"][2])
        ev, preds = _score(test_maps, masks["test"], thr, cfg)
        print(summary_line(f"rf/seed{seed}/test", save_eval(d, "test", ev, preds, extra={"threshold": thr})))
        pd.DataFrame({"feature": rf.feature_names(), "importance": model.feature_importances_}) \
            .sort_values("importance", ascending=False).to_csv(d / "importances.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/classical.yaml")
    ap.add_argument("--only", choices=("otsu", "rf"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.only in (None, "otsu"):
        run_otsu(cfg)
    if a.only in (None, "rf"):
        run_rf(cfg)


if __name__ == "__main__":
    main()
