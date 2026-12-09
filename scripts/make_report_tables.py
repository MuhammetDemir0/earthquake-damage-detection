"""Generate every number the report quotes from the run folders (single source of truth).

    python scripts/make_report_tables.py

Writes report/tables/*.tex (tables) and report/tables/numbers.tex (\\newcommand macros used in the
text), so re-running experiments and this script updates the paper without hand-copying numbers.
Experiments that have not finished yet appear as "--" / "pending".
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from quakecd.eval.aggregate import PUBLISHED
from quakecd.paths import ROOT, RUNS

TAB = ROOT / "report" / "tables"
REAL = ROOT / "data" / "realworld" / "islahiye" / "deep"

ARMS = [("classical_otsu", "Classical: Otsu + morphology"), ("classical_rf", "Classical: SLIC + Random Forest"),
        ("deep", "Deep: Siamese U-Net (RGB)"), ("hybrid", "Hybrid: U-Net + DIP branch")]
METRICS = [("pixel", "f1"), ("pixel", "iou"), ("pixel", "precision"), ("pixel", "recall"), ("pixel", "oa"),
           ("tile", "accuracy"), ("tile", "f1"), ("object", "detection_rate")]


def load(exp: str, split: str = "test") -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((RUNS / exp).glob(f"seed*/metrics_{split}.json"))]


def stat(reps: list[dict], a: str, b: str) -> tuple[float, float, int]:
    v = np.array([r[a][b] for r in reps], float) * 100
    return (float(v.mean()), float(v.std()), len(v)) if len(v) else (np.nan, np.nan, 0)


def cell(m: float, s: float, n: int, bold: bool = False) -> str:
    if n == 0:
        return "--"
    t = f"{m:.1f}" if n == 1 else f"{m:.1f}\\,$\\pm$\\,{s:.1f}"
    return f"\\textbf{{{t}}}" if bold else t


DIGIT_WORDS = {"f1": "fscore", "_f25": "quarter", "_f50": "half", "_noalign": "noalign"}


def macro_name(*parts: str) -> str:
    """LaTeX macro names cannot contain digits: f1 -> Fscore, _f25 -> Quarter, _f50 -> Half."""
    words = re.split(r"[^A-Za-z]+", " ".join(DIGIT_WORDS.get(p.lower(), p) for p in parts))
    return "".join(w.capitalize() for w in words if w)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}

    # ---- Table: main results (test) ----
    best = {}
    for a, b in METRICS:
        vals = {e: stat(load(e), a, b)[0] for e, _ in ARMS}
        best[(a, b)] = max(vals, key=lambda k: -np.inf if np.isnan(vals[k]) else vals[k])
    rows = []
    for exp, label in ARMS:
        reps = load(exp)
        cells = []
        for a, b in METRICS:
            m, s, n = stat(reps, a, b)
            cells.append(cell(m, s, n, best[(a, b)] == exp))
            macros[macro_name(exp, a, b)] = f"{m:.1f}" if n else "--"
            macros[macro_name(exp, a, b, "std")] = f"{s:.1f}" if n else "--"
        macros[macro_name(exp, "seeds")] = str(len(reps))
        rows.append(f"{label} & {len(reps)} & " + " & ".join(cells) + r" \\")
    (TAB / "results_main.tex").write_text("\n".join([
        r"\begin{tabular}{lc cccc c cc c}", r"\toprule",
        r" & & \multicolumn{5}{c}{Pixel level} & \multicolumn{2}{c}{Tile level} & Object \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}",
        r"Method & Seeds & F1 & IoU & Prec. & Rec. & OA & Acc. & F1 & Det. rate \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

    # ---- Table: comparison with published (validation split) ----
    rows = []
    for name, v in PUBLISHED.items():
        rows.append(f"{name.replace(' (Nayir et al., 2025)', '')} & {100 * v['pixel_f1']:.1f} & "
                    f"{100 * v['pixel_iou']:.1f} & {100 * v['pixel_oa']:.1f} \\\\")
    rows.append(r"\midrule")
    for exp, label in ARMS[1:]:
        reps = load(exp, "val")
        f1, iou, oa = (stat(reps, "pixel", k) for k in ("f1", "iou", "oa"))
        rows.append(f"{label} (ours) & {cell(*f1)} & {cell(*iou)} & {cell(*oa)} \\\\")
        macros[macro_name(exp, "val", "f1")] = f"{f1[0]:.1f}"
    (TAB / "results_published.tex").write_text("\n".join([
        r"\begin{tabular}{lccc}", r"\toprule", r"Method (validation split) & F1 & IoU & OA \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

    # ---- Table: RQ2 ablations (test F1) ----
    variants = [("", "100\\,\\% data, aligned (default)"), ("_f50", "50\\,\\% training data"),
                ("_f25", "25\\,\\% training data"), ("_noalign", "no radiometric alignment")]
    rows = []
    for suf, label in variants:
        cells = []
        for arm in ("deep", "hybrid"):
            reps = load(arm + suf)
            for k in ("f1", "iou"):
                m, s, n = stat(reps, "pixel", k)
                cells.append(cell(m, s, n))
                macros[macro_name(arm, suf or "full", k)] = f"{m:.1f}" if n else "--"
            macros[macro_name(arm, suf or "full", "seeds")] = str(len(reps))
        d, h = stat(load("deep" + suf), "pixel", "f1"), stat(load("hybrid" + suf), "pixel", "f1")
        gap = f"{h[0] - d[0]:+.1f}" if d[2] and h[2] else "--"
        macros[macro_name("gap", suf or "full")] = gap
        rows.append(f"{label} & " + " & ".join(cells) + f" & {gap} \\\\")
    (TAB / "ablation.tex").write_text("\n".join([
        r"\begin{tabular}{l cc cc c}", r"\toprule",
        r" & \multicolumn{2}{c}{Deep (RGB)} & \multicolumn{2}{c}{Hybrid (+DIP)} & $\Delta$F1 \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Setting & F1 & IoU & F1 & IoU & hyb.$-$deep \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

    # ---- Real-world validation (Islahiye vs Copernicus EMS) ----
    vf = REAL / "validation_cems.json"
    if vf.exists():
        v = json.loads(vf.read_text())
        rows = []
        for key, label in (("destroyed_vs_none", "Destroyed vs.\\ no visible damage"),
                           ("damaged_destroyed_vs_none", "Damaged+Destroyed vs.\\ none"),
                           ("any_damage_vs_none", "Any grade vs.\\ none")):
            r = v[key]
            rows.append(f"{label} & {r['n_pos']}/{r['n_neg']} & {r['auc_mean_prob']:.2f} & {r['precision']:.2f} & "
                        f"{r['recall']:.2f} & {r['f1']:.2f} \\\\")
            for k in ("auc_mean_prob", "precision", "recall", "f1"):
                macros[macro_name("cems", key, k)] = f"{r[k]:.2f}"
            macros[macro_name("cems", key, "tp")] = str(r["tp"])
            macros[macro_name("cems", key, "fp")] = str(r["fp"])
            macros[macro_name("cems", key, "npos")] = str(r["n_pos"])
            macros[macro_name("cems", key, "nneg")] = str(r["n_neg"])
        macros["CemsBlocks"] = str(v["blocks"])
        macros["CemsRho"] = f"{v['spearman_grade_vs_pred_frac']['rho']:.2f}"
        (TAB / "realworld.tex").write_text("\n".join([
            r"\begin{tabular}{lccccc}", r"\toprule",
            r"Positive class & pos./neg. & AUC & Prec. & Rec. & F1 \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")
        inf = json.loads((REAL / "inference.json").read_text())
        macros["SceneShiftX"] = f"{inf['global']['ecc'][0]:.1f}"
        macros["SceneShiftY"] = f"{inf['global']['ecc'][1]:.1f}"
        macros["SceneWindows"] = str(inf["windows"])
        macros["SceneLocalAccepted"] = f"{100 * inf['local_accepted']:.0f}"
        macros["SceneDamagedArea"] = f"{inf['damaged_area_m2']:,.0f}".replace(",", "{,}")

    # ---- XAI ----
    xf = RUNS / "xai" / "summary.json"
    if xf.exists():
        x = json.loads(xf.read_text())
        macros["XaiGainDeep"] = f"{x['deep']['cam_gain_median']:.1f}"
        macros["XaiGainHybrid"] = f"{x['hybrid']['cam_gain_median']:.1f}"
        macros["XaiInGtDeep"] = f"{100 * x['deep']['cam_in_gt_mean']:.0f}"
        macros["XaiGtShare"] = f"{100 * x['deep']['gt_share_mean']:.1f}"
        macros["XaiRhoGt"] = f"{x['deep']['rho_gt_mean']:.2f}"
        ra = x["ranking_agreement"]
        for key, name in (("rho_cam_deep ~ rf_importance", "XaiRankDeepRf"),
                          ("rho_cam_hybrid ~ rf_importance", "XaiRankHybridRf"),
                          ("occlusion_dF1 ~ rf_importance", "XaiRankOccRf"),
                          ("rho_cam_deep ~ occlusion_dF1", "XaiRankDeepOcc")):
            macros[name] = f"{ra[key]['rho']:.2f}"
            macros[name + "P"] = f"{ra[key]['p']:.2f}" if ra[key]["p"] >= 0.01 else "$<$0.01"
        ch = pd.DataFrame(x["channels"]).set_index("channel")
        top = ch.rho_cam_deep.sort_values(ascending=False)
        macros["XaiTopOne"], macros["XaiTopTwo"], macros["XaiTopThree"] = [t.replace("_", r"\_") for t in top.index[:3]]
        macros["XaiTopRho"] = f"{top.iloc[0]:.2f}"
        occ = x.get("occlusion", {})
        if occ:
            macros["OccSeeds"] = str(len(occ["seeds"]))
            macros["OccBase"] = ", ".join(f"{100 * v:.1f}" for v in occ["f1_no_tta"])
            macros["OccAll"] = ", ".join(f"{100 * v:.1f}" for v in occ["f1_all_dip_removed"])
            macros["OccMaxSingle"] = f"{100 * ch.occlusion_dF1.max():.1f}"
            macros["OccMaxChannel"] = ch.occlusion_dF1.idxmax().replace("_", r"\_")

    # ---- dataset ----
    eda = json.loads((ROOT / "report" / "figures" / "eda_summary.json").read_text())
    for s in ("train", "val", "test"):
        macros[macro_name("pairs", s)] = str(eda["pairs"][s])
        macros[macro_name("dmg", s)] = f"{100 * eda['damaged_pixel_frac'][s]:.1f}"
        macros[macro_name("tilepos", s)] = f"{100 * eda['tile_positive_rate']['tau=0.01'][s]:.1f}"
    thr = {e: json.loads((RUNS / e / "seed0" / "metrics_val.json").read_text())["threshold"] for e in ("deep", "hybrid")}
    macros["ThrDeep"], macros["ThrHybrid"] = f"{thr['deep']:.2f}", f"{thr['hybrid']:.2f}"

    lines = ["% generated by scripts/make_report_tables.py -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(macros)} macros, tables in {TAB}")


if __name__ == "__main__":
    main()
