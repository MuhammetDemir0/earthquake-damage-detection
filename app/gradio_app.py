"""Interactive demo: earthquake building-damage mapping from pre/post satellite image pairs.

    python app/gradio_app.py            # http://127.0.0.1:7860

Tabs
  1. KATE-CD test set   pick a test pair, compare deep vs hybrid, switch DIP alignment on/off,
                        see the error map (TP/FP/FN), the image's scores and the DIP feature maps
  2. Your own pair      upload any co-registered pre/post images; sliding-window inference
  3. Islahiye (Maxar)   real, unlabelled scene: our prediction next to the Copernicus EMS grading
"""
from __future__ import annotations

import json
from functools import lru_cache

import cv2
import gradio as gr
import matplotlib
import numpy as np

from quakecd.data.io import load_pair, manifest
from quakecd.dip.align import radiometric_align
from quakecd.dip.features import CHANNELS, change_features
from quakecd.dip.filters import denoise_pair
from quakecd.eval.metrics import confusion, scores_from_confusion
from quakecd.paths import ROOT, RUNS
from quakecd.predict import load_run, predict
from quakecd.realworld.maxar import REALWORLD

ARMS = {"Deep: Siamese U-Net (RGB)": "deep", "Hybrid: U-Net + DIP feature branch": "hybrid",
        "Deep 512 px, no alignment": "deep_512_noalign"}
SHOW_FEATURES = ("absdiff", "cva_lab", "ssim_dissim", "sobel_change", "glcm_entropy_change", "lbp_chi2", "shadow")
TP, FP, FN = np.array([40, 200, 70]), np.array([230, 40, 40]), np.array([40, 110, 255])
GSD_KATE = 0.5  # m / px (KATE-CD 0.3-0.5 m; upper bound used for areas)


@lru_cache(maxsize=4)
def model(arm: str):
    return load_run(RUNS / ARMS[arm] / "seed0")


def colorize(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, (1, 99))
    cmap = matplotlib.colormaps["RdBu_r" if lo < 0 < hi else "magma"]
    if lo < 0 < hi:
        m = max(-lo, hi)
        lo, hi = -m, m
    return (cmap(np.clip((x - lo) / (hi - lo + 1e-9), 0, 1))[..., :3] * 255).astype(np.uint8)


def overlay(img: np.ndarray, mask: np.ndarray, color=(230, 40, 40), alpha=0.5) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, np.float32)
    return out.astype(np.uint8)


def error_map(img, pred, gt, alpha=0.55):
    out = img.astype(np.float32).copy()
    p, g = pred.astype(bool), gt.astype(bool)
    for m, c in ((p & g, TP), (p & ~g, FP), (~p & g, FN)):
        out[m] = (1 - alpha) * out[m] + alpha * c
    return out.astype(np.uint8)


def heat(img, prob):
    h = (matplotlib.colormaps["inferno"](prob)[..., :3] * 255).astype(np.float32)
    return (0.45 * img + 0.55 * h).astype(np.uint8)


# ---------------------------------------------------------------- tab 1: KATE-CD
def test_choices():
    m = manifest()
    t = m[m.split == "test"].sort_values("damaged_frac", ascending=False)
    return [(f"test/{r.idx:04d} · {100 * r.damaged_frac:.1f} % damaged", int(r.idx)) for r in t.itertuples()]


def run_kate(idx, arm, align, threshold):
    p = load_pair("test", int(idx))
    run = model(arm)
    prob = predict(run, p.pre, p.post, align=align, local_reg=False)
    pred = run.binarise(prob, threshold)
    s = scores_from_confusion(*confusion(pred, p.mask))
    a1, b1 = radiometric_align(p.pre, p.post)
    a2, b2 = denoise_pair(a1, b1)
    f = change_features(a2, b2)
    feats = [(b1, "post after histogram matching + CLAHE")]
    feats += [(colorize(f[CHANNELS.index(c)]), c) for c in SHOW_FEATURES]
    md = (f"**{arm}** · threshold {threshold:.2f} · alignment {'on' if align and run.cfg['data']['align'] else 'off'}\n\n"
          f"| pixel F1 | IoU | precision | recall | predicted area | labelled area |\n|---|---|---|---|---|---|\n"
          f"| {s['f1']:.3f} | {s['iou']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | "
          f"{pred.sum() * GSD_KATE ** 2:,.0f} m² | {p.mask.sum() * GSD_KATE ** 2:,.0f} m² |\n\n"
          "<span style='color:#28c846'>■</span> correct damage &nbsp; "
          "<span style='color:#e62828'>■</span> false alarm &nbsp; "
          "<span style='color:#286eff'>■</span> missed damage")
    return (p.pre, p.post), error_map(p.post, pred, p.mask), heat(p.post, prob), md, feats


# ---------------------------------------------------------------- tab 2: upload
def run_upload(pre, post, arm, align, local_reg, threshold, gsd):
    if pre is None or post is None:
        raise gr.Error("Upload both a pre-event and a post-event image.")
    if pre.shape[:2] != post.shape[:2]:
        post = cv2.resize(post, (pre.shape[1], pre.shape[0]), interpolation=cv2.INTER_LINEAR)
        gr.Warning("Post image was resized to the pre image size; results assume co-registered images.")
    pre, post = pre[..., :3].astype(np.uint8), post[..., :3].astype(np.uint8)
    run = model(arm)
    prob = predict(run, pre, post, align=align, local_reg=local_reg)
    pred = run.binarise(prob, threshold)
    n, _, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    md = (f"**Predicted damaged area:** {pred.sum() * gsd ** 2:,.0f} m² "
          f"({100 * pred.mean():.2f} % of the image) in **{n - 1}** separate regions "
          f"(ground sampling distance {gsd} m/px).")
    return (pre, post), overlay(post, pred), heat(post, prob), md


# ---------------------------------------------------------------- tab 3: Islahiye
def islahiye_available(exp="deep") -> bool:
    d = REALWORLD / "islahiye"
    return all((d / f).exists() for f in ("pre.tif", "post.tif", f"{exp}/mask.tif", f"{exp}/blocks_validated.gpkg"))


@lru_cache(maxsize=1)
def islahiye_blocks(exp="deep"):
    import geopandas as gpd
    b = gpd.read_file(REALWORLD / "islahiye" / exp / "blocks_validated.gpkg")
    order = {"Destroyed": 0, "Damaged": 1, "Possibly damaged": 2, "No visible damage": 3}
    b["_o"] = b.damage_gra.map(order)
    return b.sort_values(["_o", "pred_frac"], ascending=[True, False]).reset_index(drop=True)


def islahiye_choices():
    b = islahiye_blocks()
    return [(f"{r.damage_gra} · predicted {r.pred_frac:.0%} · block {i}", i) for i, r in enumerate(b.itertuples())]


def run_islahiye(i, pad=80, exp="deep"):
    import rasterio
    from rasterio.windows import Window, from_bounds
    row = islahiye_blocks().iloc[int(i)]
    x0, y0, x1, y1 = row.geometry.bounds
    d = REALWORLD / "islahiye"
    with rasterio.open(d / "pre.tif") as s:
        w = from_bounds(x0, y0, x1, y1, s.transform)
        win = Window(int(w.col_off) - pad, int(w.row_off) - pad, int(w.width) + 2 * pad, int(w.height) + 2 * pad)
        pre = s.read(window=win, boundless=True).transpose(1, 2, 0)
        tr = s.window_transform(win)
    with rasterio.open(d / "post.tif") as s:
        post = s.read(window=win, boundless=True).transpose(1, 2, 0)
    with rasterio.open(d / exp / "mask.tif") as s:
        mask = s.read(1, window=win, boundless=True)
    inv = ~tr
    geom = row.geometry if row.geometry.geom_type == "Polygon" else max(row.geometry.geoms, key=lambda g: g.area)
    pts = np.array([inv * xy for xy in geom.exterior.coords], np.int32)
    out = overlay(post, mask)
    cv2.polylines(out, [pts], True, (242, 201, 76), 2)
    rep = json.loads((d / exp / "validation_cems.json").read_text())["destroyed_vs_none"]
    md = (f"**Copernicus EMS grade:** {row.damage_gra} · **our predicted damaged share:** {row.pred_frac:.0%} "
          f"(mean probability {row.mean_prob:.2f})\n\n"
          f"Whole town, *Destroyed* vs *No visible damage* blocks: AUC **{rep['auc_mean_prob']:.2f}**, "
          f"precision **{rep['precision']:.2f}**, recall **{rep['recall']:.2f}** "
          f"({rep['tp']} of {rep['n_pos']} destroyed blocks found, {rep['fp']} false alarm among {rep['n_neg']} intact).")
    return (pre, post), out, md


# ---------------------------------------------------------------- UI
def build() -> gr.Blocks:
    with gr.Blocks(title="Earthquake damage mapping") as demo:
        gr.Markdown("# Earthquake building-damage mapping from satellite image pairs\n"
                    "Classical DIP pipeline (alignment, filtering, change features) + Siamese U-Net, "
                    "trained on KATE-CD (Kahramanmaraş 2023). Drag the slider to compare before/after.")
        arm = gr.Radio(list(ARMS), value=list(ARMS)[0], label="Model")
        with gr.Tab("KATE-CD test set"):
            with gr.Row():
                idx = gr.Dropdown(test_choices(), value=test_choices()[0][1], label="Test pair")
                align = gr.Checkbox(True, label="Radiometric alignment (DIP step 1)")
                thr = gr.Slider(0.05, 0.95, value=0.6, step=0.05, label="Decision threshold")
            go = gr.Button("Detect damage", variant="primary")
            with gr.Row():
                sl = gr.ImageSlider(label="pre | post", max_height=520)
                err = gr.Image(label="prediction vs label", height=520)
                hm = gr.Image(label="damage probability", height=520)
            md = gr.Markdown()
            feats = gr.Gallery(label="DIP change features (input of the hybrid branch)", columns=4, height=420)
            go.click(run_kate, [idx, arm, align, thr], [sl, err, hm, md, feats])
            idx.change(run_kate, [idx, arm, align, thr], [sl, err, hm, md, feats])
        with gr.Tab("Your own pair"):
            with gr.Row():
                up_pre = gr.Image(label="pre-event image", type="numpy")
                up_post = gr.Image(label="post-event image", type="numpy")
            with gr.Row():
                u_align = gr.Checkbox(True, label="Radiometric alignment")
                u_reg = gr.Checkbox(True, label="Local co-registration (phase correlation)")
                u_thr = gr.Slider(0.05, 0.95, value=0.6, step=0.05, label="Decision threshold")
                u_gsd = gr.Number(0.5, label="Ground sampling distance (m/px)")
            u_go = gr.Button("Detect damage", variant="primary")
            with gr.Row():
                u_sl = gr.ImageSlider(label="pre | post", max_height=520)
                u_ov = gr.Image(label="predicted damage", height=520)
                u_hm = gr.Image(label="damage probability", height=520)
            u_md = gr.Markdown()
            u_go.click(run_upload, [up_pre, up_post, arm, u_align, u_reg, u_thr, u_gsd], [u_sl, u_ov, u_hm, u_md])
            ex = sorted((ROOT / "app" / "examples").glob("*_pre.png"))
            if ex:
                gr.Examples([[str(p), str(p).replace("_pre", "_post")] for p in ex], [up_pre, up_post])
        if islahiye_available():
            with gr.Tab("Islahiye (real Maxar scene)"):
                gr.Markdown("Unlabelled Maxar Open Data scene (pre 27 Dec 2022, post 7 Feb 2023, 0.5 m). Our map "
                            "(red) is compared with the independent Copernicus EMS EMSR648 grading (yellow outline).")
                blk = gr.Dropdown(islahiye_choices(), value=0, label="Copernicus building block")
                with gr.Row():
                    i_sl = gr.ImageSlider(label="pre | post", max_height=560)
                    i_ov = gr.Image(label="our prediction + CEMS block", height=560)
                i_md = gr.Markdown()
                blk.change(run_islahiye, blk, [i_sl, i_ov, i_md])
                demo.load(run_islahiye, blk, [i_sl, i_ov, i_md])
        demo.load(run_kate, [idx, arm, align, thr], [sl, err, hm, md, feats])
        # each arm has its own threshold tuned on the KATE-CD validation split
        arm.change(lambda a: (round(model(a).threshold, 2),) * 2, arm, [thr, u_thr])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860)
