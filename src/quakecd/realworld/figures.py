"""Figures and an interactive web map for a validated scene.

    python -m quakecd.realworld.figures --scene islahiye --experiment deep

Writes to report/figures/:
  realworld_<scene>_overview.png   post image, our damage mask, CEMS blocks coloured by grade
  realworld_<scene>_zooms.png      pre | post | prediction for the most damaged blocks
  realworld_<scene>_grades.png     predicted damaged share per CEMS grade (box plot)
  realworld_<scene>_shifts.png     local co-registration shifts (quiver)
and data/realworld/<scene>/<experiment>/map.html (folium; open in a browser).
"""
from __future__ import annotations

import argparse
import base64
import io
import json

import cv2
import folium
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject

from quakecd.paths import FIGURES
from quakecd.realworld.maxar import REALWORLD
from quakecd.realworld.validate import GRADES

GRADE_COLORS = {"No visible damage": "#9e9e9e", "Possibly damaged": "#f2c94c", "Damaged": "#f2994a",
                "Destroyed": "#c0392b"}


def _read(path):
    with rasterio.open(path) as s:
        return s.read(), s.transform, s.crs


def quicklook(arr: np.ndarray, f: int) -> np.ndarray:
    img = arr.transpose(1, 2, 0) if arr.ndim == 3 else arr
    return cv2.resize(img, (img.shape[1] // f, img.shape[0] // f), interpolation=cv2.INTER_AREA)


def overlay_mask(img, mask, color=(255, 30, 30), alpha=0.6):
    out = img.astype(np.float32).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out.astype(np.uint8)


def fig_overview(scene, exp, f=6):
    post, tr, crs = _read(REALWORLD / scene / "post.tif")
    mask, _, _ = _read(REALWORLD / scene / exp / "mask.tif")
    q = quicklook(post, f)
    # area interpolation of a 0/1 mask = coverage share; any coverage keeps the small damage visible
    m = cv2.resize(mask[0].astype(np.float32), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_AREA) > 0
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    b = gpd.read_file(REALWORLD / scene / exp / "blocks_validated.gpkg")
    ext = (tr.c, tr.c + tr.a * post.shape[2], tr.f + tr.e * post.shape[1], tr.f)
    fig, ax = plt.subplots(1, 2, figsize=(13, 10))
    ax[0].imshow(overlay_mask(q, m), extent=ext)
    ax[0].set_title("Post-event (Maxar WV-3, 7 Feb 2023) + predicted damage (red)")
    ax[1].imshow(q, extent=ext, alpha=0.55)
    for g in GRADES:
        s = b[b.damage_gra == g]
        if len(s):
            s.plot(ax=ax[1], facecolor="none", edgecolor=GRADE_COLORS[g], linewidth=1.2, label=g)
    ax[1].set_title("Copernicus EMSR648 grading (independent reference)")
    handles = [plt.Line2D([], [], color=GRADE_COLORS[g], lw=3, label=g) for g in GRADES]
    ax[1].legend(handles=handles, loc="lower right", fontsize=8)
    for a in ax:
        a.set_xlim(*b.total_bounds[[0, 2]] + np.array([-300, 300]))
        a.set_ylim(*b.total_bounds[[1, 3]] + np.array([-300, 300]))
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURES / f"realworld_{scene}_overview.png", dpi=110)
    plt.close(fig)


def fig_zooms(scene, exp, n=4, pad=60):
    pre, tr, _ = _read(REALWORLD / scene / "pre.tif")
    post, _, _ = _read(REALWORLD / scene / "post.tif")
    prob, _, _ = _read(REALWORLD / scene / exp / "prob.tif")
    mask, _, _ = _read(REALWORLD / scene / exp / "mask.tif")
    b = gpd.read_file(REALWORLD / scene / exp / "blocks_validated.gpkg")
    pick = b[b.damage_gra == "Destroyed"].sort_values("pred_frac", ascending=False)
    pick = gpd.GeoDataFrame(list(pick.head(n - 1).itertuples(index=False)) +
                            list(b[b.damage_gra == "Destroyed"].sort_values("pred_frac").head(1).itertuples(index=False)),
                            columns=b.columns, crs=b.crs)
    inv = ~tr
    fig, ax = plt.subplots(len(pick), 3, figsize=(4.6, 1.62 * len(pick)))   # printed size, inches
    for r, row in enumerate(pick.itertuples()):
        x0, y0, x1, y1 = row.geometry.bounds
        c0, r0 = [int(v) for v in inv * (x0, y1)]
        c1, r1 = [int(v) for v in inv * (x1, y0)]
        c0, r0 = max(0, c0 - pad), max(0, r0 - pad)
        c1, r1 = c1 + pad, r1 + pad
        crop = lambda a: a[:, r0:r1, c0:c1].transpose(1, 2, 0)
        p, q = crop(pre), crop(post)
        mk = mask[0, r0:r1, c0:c1].astype(bool)
        poly = np.array(row.geometry.exterior.coords) if row.geometry.geom_type == "Polygon" else \
            np.array(max(row.geometry.geoms, key=lambda g: g.area).exterior.coords)
        px = np.array([inv * tuple(xy) for xy in poly]) - [c0, r0]
        for c, (im, t) in enumerate(((p, "pre (27 Dec 2022)"), (q, "post (7 Feb 2023)"),
                                     (overlay_mask(q, mk), f"prediction · share {row.pred_frac:.0%}"))):
            ax[r, c].imshow(im)
            ax[r, c].plot(px[:, 0], px[:, 1], color="#f2c94c", lw=1.2)
            ax[r, c].set_axis_off()
            ax[r, c].set_title(t, fontsize=6.5, pad=2)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    fig.savefig(FIGURES / f"realworld_{scene}_zooms.png", dpi=300)
    plt.close(fig)


def fig_grades(scene, exp):
    b = gpd.read_file(REALWORLD / scene / exp / "blocks_validated.gpkg")
    rep = json.loads((REALWORLD / scene / exp / "validation_cems.json").read_text())
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    data = [b.loc[b.damage_gra == g, "pred_frac"] * 100 for g in GRADES]
    bp = ax.boxplot(data, tick_labels=[f"{g}\n(n={len(d)})" for g, d in zip(GRADES, data)], patch_artist=True,
                    showfliers=True, flierprops=dict(markersize=3))
    for patch, g in zip(bp["boxes"], GRADES):
        patch.set_facecolor(GRADE_COLORS[g])
    ax.axhline(10, color="k", ls="--", lw=0.8)
    ax.text(4.45, 11, "rule: 10 %", fontsize=7, ha="right")
    ax.tick_params(labelsize=7)
    d = rep["destroyed_vs_none"]
    ax.set_title(f"Share of block predicted damaged · Destroyed vs none: AUC {d['auc_mean_prob']:.2f}, "
                 f"P {d['precision']:.2f}, R {d['recall']:.2f}", fontsize=7.5)
    ax.set_ylabel("predicted damaged area (%)", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / f"realworld_{scene}_grades.png", dpi=300)
    plt.close(fig)


def fig_shifts(scene, exp):
    s = np.load(REALWORLD / scene / exp / "local_shifts.npy")
    ok = s[:, 5] > 0
    fig, ax = plt.subplots(figsize=(5, 7))
    ax.quiver(s[ok, 1] + 256, -(s[ok, 0] + 256), s[ok, 2], -s[ok, 3], np.hypot(s[ok, 2], s[ok, 3]),
              cmap="viridis", scale=60)
    ax.set_aspect("equal")
    ax.set_title(f"Residual local shift after global ECC\n(median |d| = {np.median(np.hypot(s[ok, 2], s[ok, 3])):.2f} px, "
                 f"{ok.mean():.0%} windows accepted)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURES / f"realworld_{scene}_shifts.png", dpi=120)
    plt.close(fig)


def _png_wgs84(arr, tr, crs, f, rgba_fn):
    """Downsample, reproject to EPSG:4326 and encode as PNG data URL + lat/lon bounds for folium."""
    small = np.stack([quicklook(a, f) for a in arr]) if arr.ndim == 3 else quicklook(arr, f)[None]
    small_tr = tr * tr.scale(arr.shape[-1] / small.shape[-1], arr.shape[-2] / small.shape[-2])
    h, w = small.shape[-2:]
    left, top = small_tr * (0, 0)
    right, bottom = small_tr * (w, h)
    dst_tr, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, left, bottom, right, top)
    out = np.zeros((small.shape[0], dh, dw), small.dtype)
    for i in range(small.shape[0]):
        reproject(small[i], out[i], src_transform=small_tr, src_crs=crs, dst_transform=dst_tr,
                  dst_crs="EPSG:4326", resampling=Resampling.nearest)
    img = Image.fromarray(rgba_fn(out))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    lon0, lat1 = dst_tr * (0, 0)
    lon1, lat0 = dst_tr * (dw, dh)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), [[lat0, lon0], [lat1, lon1]]


def web_map(scene, exp, f=4):
    d = REALWORLD / scene
    pre, tr, crs = _read(d / "pre.tif")
    post, _, _ = _read(d / "post.tif")
    mask, _, _ = _read(d / exp / "mask.tif")
    rgb = lambda o: np.dstack([o[0], o[1], o[2], np.where(o.max(0) > 0, 255, 0).astype(np.uint8)])
    red = lambda o: np.dstack([np.full_like(o[0], 230), np.full_like(o[0], 30), np.full_like(o[0], 30),
                               np.where(o[0] > 0, 200, 0).astype(np.uint8)])
    b = gpd.read_file(d / exp / "blocks_validated.gpkg").to_crs("EPSG:4326")
    cen = [b.geometry.union_all().centroid.y, b.geometry.union_all().centroid.x]
    m = folium.Map(location=cen, zoom_start=15, tiles="OpenStreetMap", max_zoom=20)
    for name, arr, fn, show in (("pre-event (Maxar, 27 Dec 2022)", pre, rgb, False),
                                ("post-event (Maxar, 7 Feb 2023)", post, rgb, True),
                                ("predicted damage", (mask > 0).astype(np.uint8) * 255, red, True)):
        url, bounds = _png_wgs84(arr, tr, crs, f if arr.shape[0] == 3 else 2, fn)
        folium.raster_layers.ImageOverlay(url, bounds, name=name, show=show).add_to(m)
    keep = ["damage_gra", "pred_frac", "mean_prob", "geometry"]
    folium.GeoJson(b[keep], name="Copernicus EMSR648 grading",
                   style_function=lambda ft: {"color": GRADE_COLORS[ft["properties"]["damage_gra"]],
                                              "weight": 2, "fillOpacity": 0},
                   tooltip=folium.GeoJsonTooltip(["damage_gra", "pred_frac", "mean_prob"],
                                                 aliases=["CEMS grade", "predicted share", "mean prob."],
                                                 localize=True)).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    out = d / exp / "map.html"
    m.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--experiment", default="deep")
    a = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_grades(a.scene, a.experiment)
    fig_shifts(a.scene, a.experiment)
    fig_zooms(a.scene, a.experiment)
    fig_overview(a.scene, a.experiment)
    print("map:", web_map(a.scene, a.experiment))


if __name__ == "__main__":
    main()
