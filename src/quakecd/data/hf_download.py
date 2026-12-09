"""Download KATE-CD from Hugging Face and unpack it into PNG pairs.

    python -m quakecd.data.hf_download [--force]

Source: https://huggingface.co/datasets/CSCRS/kate-cd (CC0 1.0), official split 404 / 44 / 38.
The parquet files carry no file names or city labels, so pairs are numbered by their row index.
"""
from __future__ import annotations

import argparse
import hashlib
import io

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

from quakecd.paths import HF_DIR, RAW

REPO_ID = "CSCRS/kate-cd"
PARQUETS = {
    "train": "data/train-00000-of-00001.parquet",
    "val": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}
EXPECTED = {"train": 404, "val": 44, "test": 38}


def _decode(cell) -> Image.Image:
    data = cell["bytes"] if isinstance(cell, dict) else cell
    return Image.open(io.BytesIO(data))


def _mask_to_binary(img: Image.Image) -> np.ndarray:
    """Label images may be L, RGB or palette; any non-zero pixel is 'damaged'."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    return (arr > 0).astype(np.uint8)


def _md5(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def download(force: bool = False) -> pd.DataFrame:
    HF_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, remote in PARQUETS.items():
        local = hf_hub_download(REPO_ID, remote, repo_type="dataset", local_dir=HF_DIR)
        df = pd.read_parquet(local)
        assert len(df) == EXPECTED[split], f"{split}: {len(df)} rows, expected {EXPECTED[split]}"
        out = RAW / split
        out.mkdir(parents=True, exist_ok=True)
        for idx, r in tqdm(df.iterrows(), total=len(df), desc=split):
            stem = out / f"{idx:04d}"
            pre = np.asarray(_decode(r["pre_image"]).convert("RGB"))
            post = np.asarray(_decode(r["post_image"]).convert("RGB"))
            mask = _mask_to_binary(_decode(r["label"]))
            assert pre.shape == post.shape and pre.shape[:2] == mask.shape, (split, idx)
            if force or not (stem.parent / f"{stem.name}_mask.png").exists():
                Image.fromarray(pre).save(f"{stem}_pre.png")
                Image.fromarray(post).save(f"{stem}_post.png")
                Image.fromarray(mask * 255).save(f"{stem}_mask.png")
            rows.append(dict(
                split=split, idx=idx, height=mask.shape[0], width=mask.shape[1],
                damaged_frac=float(mask.mean()), pre_md5=_md5(pre), post_md5=_md5(post),
            ))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(RAW / "manifest.csv", index=False)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rewrite PNGs that already exist")
    m = download(force=ap.parse_args().force)
    print(m.groupby("split").agg(n=("idx", "size"), damaged_frac=("damaged_frac", "mean"),
                                 with_damage=("damaged_frac", lambda s: (s > 0).mean())))
    dup = m[m.duplicated("pre_md5", keep=False) | m.duplicated("post_md5", keep=False)]
    print(f"pairs sharing an identical pre or post image: {len(dup)}")


if __name__ == "__main__":
    main()
