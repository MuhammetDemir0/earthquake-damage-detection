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

ARMS = [("classical_otsu", "Otsu + morphology"), ("classical_rf", "SLIC + Random Forest"),
        ("deep", "Deep: Siamese U-Net"), ("hybrid", "Hybrid: U-Net + DIP"),
        ("deep_512_noalign", "Deep, 512\\,px, no align."),
        ("hybrid_512_noalign", "Hybrid, 512\\,px, no align.")]
TUNED = {"deep_512_noalign", "hybrid_512_noalign"}   # setting selected on val after the main study (PR #2)
# Reproduction and further experiments of the deep arm: (experiment, description)
EXTRA = [("deep", "Default (256\\,px crops, aligned)"), ("deep_mac", "Default, other hardware"),
         ("deep_noalign", "No radiometric alignment"), ("deep_crop512", "Whole 512\\,px tiles"),
         ("deep_crop512_noalign", "Whole 512\\,px tiles, no alignment"),
         ("deep_512_noalign", "Whole 512\\,px tiles, no alignment"), ("deep_r50", "ResNet-50 encoder"),
         ("deep_medbfs", "Trained on MEDBFS only (zero-shot)"),
         ("deep_medbfs_ft", "MEDBFS pre-training, KATE-CD fine-tuning")]
METRICS = [("pixel", "f1"), ("pixel", "iou"), ("pixel", "precision"), ("pixel", "recall"), ("pixel", "oa"),
           ("tile", "accuracy"), ("tile", "f1"), ("object", "detection_rate")]


def seed_dirs(exp: str) -> list:
    return sorted(d for d in (RUNS / exp).glob("seed*") if (d / "metrics_test.json").exists())


def metrics_file(d, split: str):
    """Learned arms store metrics before and after the shared morphological post-processing; the report
    uses the post-processed ones (`*_post`), as the classical arms (whose own metrics already include it)."""
    post = d / f"metrics_{split}_post.json"
    return post if post.exists() else d / f"metrics_{split}.json"


def load(exp: str, split: str = "test") -> list[dict]:
    return [json.loads(metrics_file(d, split).read_text()) for d in seed_dirs(exp)]


def per_image(exp: str, split: str = "test") -> dict[str, pd.DataFrame]:
    out = {}
    for d in seed_dirs(exp):
        f = d / f"per_image_{split}_post.csv"
        f = f if f.exists() else d / f"per_image_{split}.csv"
        out[d.name] = pd.read_csv(f, dtype={"key": str}).set_index("key")
    return out


def paired_gap(exp_a: str, exp_b: str, split: str = "test", n_boot: int = 10000, seed: int = 0):
    """F1(b) - F1(a) in points with a paired bootstrap 95 % CI over test images.

    Seeds present in both experiments are pooled: per image, true/false positives and false negatives are
    summed over seeds, and the micro F1 of each arm is computed from the resampled images. Resampling the
    same images for both arms keeps the pairing, so image difficulty cancels out."""
    a, b = per_image(exp_a, split), per_image(exp_b, split)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    keys = a[seeds[0]].index
    def counts(runs):
        return sum(runs[s].loc[keys, ["tp", "fp", "fn"]].to_numpy(float) for s in seeds)
    ca, cb = counts(a), counts(b)
    f1 = lambda c: 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
    idx = np.random.default_rng(seed).integers(0, len(keys), (n_boot, len(keys)))
    diff = 100 * (f1(cb[idx].sum(1)) - f1(ca[idx].sum(1)))
    point = 100 * (f1(cb.sum(0)) - f1(ca.sum(0)))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"gap": float(point), "lo": float(lo), "hi": float(hi), "seeds": len(seeds),
            "p_b_better": float((diff > 0).mean())}


def stat(reps: list[dict], a: str, b: str) -> tuple[float, float, int]:
    v = np.array([r[a][b] for r in reps], float) * 100
    if not len(v):
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)   # sample std over seeds


def cell(m: float, s: float, n: int, bold: bool = False) -> str:
    if n == 0:
        return "--"
    t = f"{m:.1f}" if n == 1 else f"{m:.1f}\\,$\\pm$\\,{s:.1f}"
    return f"\\textbf{{{t}}}" if bold else t


DIGIT_WORDS = {"f1": "fscore", "_f25": "quarter", "_f50": "half", "_noalign": "noalign"}
SUB_WORDS = {"512": "tile", "r50": "resfifty"}   # digits inside experiment names


def macro_name(*parts: str) -> str:
    """LaTeX macro names cannot contain digits: f1 -> Fscore, _f25 -> Quarter, _f50 -> Half."""
    parts = [DIGIT_WORDS.get(p.lower(), p) for p in parts]
    for k, v in SUB_WORDS.items():
        parts = [p.replace(k, v) for p in parts]
    words = re.split(r"[^A-Za-z]+", " ".join(parts))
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
        if exp in TUNED and not any(r == r"\midrule" for r in rows):
            rows.append(r"\midrule")
        rows.append(f"{label} & {len(reps)} & " + " & ".join(cells) + r" \\")
    (TAB / "results_main.tex").write_text("\n".join([
        r"\begin{tabular}{lc cccc c cc c}", r"\toprule",
        r" & & \multicolumn{5}{c}{Pixel level} & \multicolumn{2}{c}{Tile level} & Object \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}",
        r"Method & Seeds & F1 & IoU & Prec. & Rec. & OA & Acc. & F1 & Det. rate \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

    # ---- Table: confusion matrices (test), counts summed over seeds ----
    rows = []
    for exp, label in ARMS[1:4]:
        reps = load(exp)
        c = {lv: {k: sum(r[lv][k] for r in reps) for k in ("tp", "fn", "fp", "tn")} for lv in ("tile", "pixel")}
        for i, (actual, hit, miss) in enumerate((("damaged", "tp", "fn"), ("intact", "fp", "tn"))):
            cells = []
            for lv in ("tile", "pixel"):
                n = c[lv][hit] + c[lv][miss]
                cells += [f"{c[lv][k]:,}".replace(",", "{,}") + f" ({100 * c[lv][k] / n:.1f})" for k in (hit, miss)]
            rows.append(f"{label if i == 0 else ''} & {actual} & " + " & ".join(cells) + r" \\")
        for k, v in c["tile"].items():
            macros[macro_name(exp, "conf tile", k)] = f"{v:,}".replace(",", "{,}")
        macros[macro_name(exp, "conf tile damaged")] = str(c["tile"]["tp"] + c["tile"]["fn"])
        macros[macro_name(exp, "conf tile intact")] = f"{c['tile']['fp'] + c['tile']['tn']:,}".replace(",", "{,}")
        rows.append(r"\addlinespace")
    (TAB / "confusion.tex").write_text("\n".join([
        r"\begin{tabular}{ll rr rr}", r"\toprule",
        r" & & \multicolumn{2}{c}{Tiles, predicted} & \multicolumn{2}{c}{Pixels, predicted} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Method & Actual & damaged & intact & damaged & intact \\", r"\midrule",
        *rows[:-1], r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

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

    # ---- Paired comparisons (hybrid - deep), bootstrap CI over test images ----
    for suf in ("", "_f50", "_f25", "_noalign", "_512_noalign"):
        g = paired_gap("deep" + suf, "hybrid" + suf)
        key = suf or "full"
        if g:
            macros[macro_name("gapci", key)] = f"[{g['lo']:+.1f}, {g['hi']:+.1f}]"
            macros[macro_name("gappaired", key)] = f"{g['gap']:+.1f}"
            macros[macro_name("gapprob", key)] = f"{g['p_b_better']:.2f}"
        else:
            macros[macro_name("gapci", key)] = macros[macro_name("gappaired", key)] = "--"
            macros[macro_name("gapprob", key)] = "--"
    g = paired_gap("deep", "deep_512_noalign")
    macros["TileGainCi"] = f"[{g['lo']:+.1f}, {g['hi']:+.1f}]" if g else "--"
    macros["TileGain"] = f"{g['gap']:+.1f}" if g else "--"

    # ---- Table: reproduction and further experiments of the deep arm ----
    rows = []
    for exp, label in EXTRA:
        reps_v, reps_t = load(exp, "val"), load(exp)
        if not reps_t:
            rows.append(f"{label} & -- & -- & -- & -- \\\\")
            for k in ("val", "test"):
                macros[macro_name("extra", exp, k)] = macros[macro_name("extra", exp, k, "std")] = "--"
            continue
        import yaml
        dev = yaml.safe_load((seed_dirs(exp)[0] / "config.yaml").read_text()).get("run", {}).get("device", "cuda")
        hw = "Apple M2" if dev == "mps" else "RTX 4050"
        v, t = stat(reps_v, "pixel", "f1"), stat(reps_t, "pixel", "f1")
        rows.append(f"{label} & {hw} & {t[2]} & {cell(*v)} & {cell(*t)} \\\\")
        for k, val in (("val", v), ("test", t)):
            macros[macro_name("extra", exp, k)] = f"{val[0]:.1f}"
            macros[macro_name("extra", exp, k, "std")] = f"{val[1]:.1f}"
        macros[macro_name("extra", exp, "seeds")] = str(t[2])
    (TAB / "extra.tex").write_text("\n".join([
        r"\begin{tabular}{llccc}", r"\toprule", r"Deep arm & GPU & Seeds & Val F1 & Test F1 \\", r"\midrule",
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
