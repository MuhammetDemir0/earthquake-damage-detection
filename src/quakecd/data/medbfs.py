"""Convert MEDBFS country zips into the KATE-CD file layout, for pre-training on other earthquakes.

MEDBFS = Multi-scale Earthquake Damaged Building Feature Set (Data 2024, 9(7), 88;
Zenodo record 11241134, CC BY-NC 4.0). Each country zip holds
    <Country>/Image/Pre-disaster/<key>.tif, <Country>/Image/Post-disaster/<key>.tif, <Country>/Label/<key>.tif
(512 x 512 px; label 0 = intact / background, 1 = severe damage, 2 = collapse).

    python -m quakecd.data.medbfs --zips ~/.quakecd/medbfs/_dl Morocco China Afuhanistan

writes data/medbfs/train/{idx:04d}_{pre,post,mask}.png and data/medbfs/manifest.csv, the same
layout as data/raw, so KateCD(..., root=DATA / "medbfs") can read it.

- 16-bit images (the Afghanistan pre-event GF-2 tiles) are stretched per channel, 1st..99th
  percentile, to 8 bit; this also removes their blue cast.
- Tiles are resampled to KATE-CD's ~0.5 m ground sampling distance, so a building covers about the
  same number of pixels as in KATE-CD (Morocco 0.3 m -> 307 px, China 0.61 m -> 625 px).
  The paper gives 0.75 m for Afghanistan and the README 0.5 m; it is left at native size.
- Labels 1 and 2 both become "damaged": KATE-CD has one damaged class.
- Not used: the Mexico part (taken from xBD) and the Turkiye part (Kahramanmaras / Gaziantep,
  the area of the KATE-CD tiles, so it could overlap the KATE-CD test set).
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

from quakecd.paths import DATA

GSD_M = {"Morocco": 0.3, "China": 0.61, "Afuhanistan": 0.5}
TARGET_GSD_M = 0.5


def to_uint8(img: np.ndarray) -> np.ndarray:
    img = img[..., :3]
    if img.dtype == np.uint8:
        return img
    out = np.empty(img.shape, np.uint8)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], (1, 99))
        out[..., c] = np.clip((img[..., c].astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255)
    return out


def resample(pre: np.ndarray, post: np.ndarray, mask: np.ndarray, scale: float):
    if abs(scale - 1.0) < 1e-3:
        return pre, post, mask
    h, w = mask.shape
    size = (round(w * scale), round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return (cv2.resize(pre, size, interpolation=interp), cv2.resize(post, size, interpolation=interp),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))


def convert(zips: Path, countries: list[str], out: Path) -> pd.DataFrame:
    (out / "train").mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0
    for country in countries:
        z = zipfile.ZipFile(zips / f"{country}.zip")
        labels = sorted(n for n in z.namelist() if "/Label/" in n and n.endswith(".tif"))
        scale = GSD_M[country] / TARGET_GSD_M
        for n in labels:
            key = n.rsplit("/", 1)[1]
            root = n.split("/Label/")[0]
            read = lambda part: tifffile.imread(io.BytesIO(z.read(f"{root}/Image/{part}/{key}")))
            pre, post = to_uint8(read("Pre-disaster")), to_uint8(read("Post-disaster"))
            mask = (tifffile.imread(io.BytesIO(z.read(n))) > 0).astype(np.uint8) * 255
            pre, post, mask = resample(pre, post, mask, scale)
            stem = out / "train" / f"{idx:04d}"
            cv2.imwrite(f"{stem}_pre.png", cv2.cvtColor(pre, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{stem}_post.png", cv2.cvtColor(post, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{stem}_mask.png", mask)
            rows.append({"split": "train", "idx": idx, "height": mask.shape[0], "width": mask.shape[1],
                         "damaged_frac": float((mask > 0).mean()), "country": country, "key": key})
            idx += 1
        print(f"{country}: {len(labels)} pairs, scale {scale:.2f}", flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(out / "manifest.csv", index=False)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", type=Path, required=True, help="folder with the downloaded <Country>.zip files")
    ap.add_argument("--out", type=Path, default=DATA / "medbfs")
    ap.add_argument("countries", nargs="+", choices=sorted(GSD_M))
    a = ap.parse_args()
    m = convert(a.zips.expanduser(), a.countries, a.out)
    print(f"{len(m)} pairs -> {a.out}; damaged share mean {m.damaged_frac.mean():.3f}")


if __name__ == "__main__":
    main()
