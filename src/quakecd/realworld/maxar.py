"""Access to raw Maxar Open Data scenes of the 2023 Türkiye earthquakes (CC BY-NC 4.0).

The event is published as a STAC catalogue of analysis-ready (ARD) tiles: each tile is a cloud-optimised
GeoTIFF (COG) on a fixed UTM-zone quadkey grid, so pre- and post-event tiles of the same quadkey share
the same projection (EPSG:32637) and pixel grid origin. We therefore never download whole tiles: GDAL
reads only the byte ranges of the requested window over HTTP.

    python -m quakecd.realworld.maxar --name islahiye --bbox 36.606 36.982 36.656 37.046 \
        --pre-date 2022-12-27 --pre-id 10300100E0287700 --post-date 2023-02-07 --post-id 1040010082698700
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds

from quakecd.paths import DATA

EVENT = "https://maxar-opendata.s3.amazonaws.com/events/Kahramanmaras-turkey-earthquake-23"
REALWORLD = DATA / "realworld"

# anonymous, range-request-only reading of public COGs
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", VSI_CACHE="TRUE")


def _json(url: str) -> dict:
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def acquisition_items(acq_id: str) -> list[dict]:
    """All tile items of one acquisition (one satellite pass)."""
    col = _json(f"{EVENT}/ard/acquisition_collections/{acq_id}_collection.json")
    urls = [f"{EVENT}/ard/" + "/".join(l["href"].split("/")[-4:]) for l in col["links"] if l["rel"] == "item"]
    with ThreadPoolExecutor(16) as ex:
        items = list(ex.map(_json, urls))
    for it, u in zip(items, urls):
        it["_url"] = u
    return items


def covering(items: list[dict], bbox: tuple[float, float, float, float]) -> list[dict]:
    x0, y0, x1, y1 = bbox
    return [it for it in items if it["bbox"][0] < x1 and it["bbox"][2] > x0 and it["bbox"][1] < y1 and it["bbox"][3] > y0]


def visual_href(item: dict) -> str:
    href = item["assets"]["visual"]["href"]
    return href if href.startswith("http") else item["_url"].rsplit("/", 1)[0] + "/" + href.lstrip("./")


def read_mosaic(items: list[dict], bbox_lonlat, res: float, out_path) -> None:
    """Mosaic the visual (RGB) COGs of `items` over `bbox_lonlat` at `res` metres into a GeoTIFF."""
    with rasterio.Env(**GDAL_ENV):
        srcs = [rasterio.open("/vsicurl/" + visual_href(it)) for it in items]
        crs = srcs[0].crs
        bounds = transform_bounds("EPSG:4326", crs, *bbox_lonlat)
        # snap to the resolution grid so pre and post mosaics are pixel-aligned
        bounds = tuple(np.floor(np.array(bounds) / res) * res)
        arr, transform = merge(srcs, bounds=bounds, res=res, nodata=0, resampling=rasterio.enums.Resampling.bilinear)
        for s in srcs:
            s.close()
    profile = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=arr.dtype,
                   crs=crs, transform=transform, nodata=0, compress="deflate", tiled=True, photometric="RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("LON0", "LAT0", "LON1", "LAT1"))
    ap.add_argument("--pre-id", required=True)
    ap.add_argument("--post-id", required=True)
    ap.add_argument("--res", type=float, default=0.5, help="output resolution in metres (KATE-CD: 0.3-0.5)")
    a = ap.parse_args()
    out = REALWORLD / a.name
    meta = {"bbox": a.bbox, "res": a.res}
    for tag, acq in (("pre", a.pre_id), ("post", a.post_id)):
        items = covering(acquisition_items(acq), a.bbox)
        if not items:
            raise SystemExit(f"{tag}: acquisition {acq} does not cover {a.bbox}")
        print(f"{tag}: {acq}, {len(items)} tiles -> reading window ...", flush=True)
        read_mosaic(items, a.bbox, a.res, out / f"{tag}.tif")
        p = items[0]["properties"]
        meta[tag] = {"acquisition": acq, "datetime": p.get("datetime"), "gsd": p.get("gsd"),
                     "off_nadir": p.get("view:off_nadir"), "sun_elevation": p.get("view:sun_elevation"),
                     "platform": p.get("platform"), "tiles": [it["id"] for it in items]}
    (out / "scene.json").write_text(json.dumps(meta, indent=2))
    print("written", out)


if __name__ == "__main__":
    main()
