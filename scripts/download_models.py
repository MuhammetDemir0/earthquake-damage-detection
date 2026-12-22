"""Download the demo files from the GitHub release: pretrained models (seed 0) and the Islahiye scene.

    python scripts/download_models.py            # all models + Islahiye scene
    python scripts/download_models.py deep       # one model
    python scripts/download_models.py islahiye   # only the scene of the Islahiye tab

The files (~100 MB each) are too large for git, so they live as assets of the release
`models-v1`. Each zip unpacks into the repository root: runs/<model>/seed0/ (weights, config, tuned
threshold, metrics) and, for the hybrid arm, data/cache/default/stats.json (DIP feature statistics).
The scene unpacks into data/realworld/islahiye/. Its images are JPEG-compressed for display; run
quakecd.realworld.maxar for the original data. Sources and licences: ATTRIBUTION.txt in that folder.

The download uses the GitHub CLI: install it
(https://cli.github.com) and run `gh auth login` once.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "MuhammetDemir0/earthquake-damage-detection"
TAG = "models-v1"
# name: (release asset, file that shows it is installed)
ASSETS = {
    "deep": ("quakecd-deep-seed0.zip", "runs/deep/seed0/best.pth"),
    "hybrid": ("quakecd-hybrid-seed0.zip", "runs/hybrid/seed0/best.pth"),
    "deep_512_noalign": ("quakecd-deep_512_noalign-seed0.zip", "runs/deep_512_noalign/seed0/best.pth"),
    "islahiye": ("quakecd-islahiye-scene.zip", "data/realworld/islahiye/deep/blocks_validated.gpkg"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help=f"{', '.join(ASSETS)} (default: all)")
    ap.add_argument("--force", action="store_true", help="download even if the files already exist")
    args = ap.parse_args()
    names = args.names or list(ASSETS)
    if unknown := [n for n in names if n not in ASSETS]:
        ap.error(f"unknown name: {', '.join(unknown)} (choose from {', '.join(ASSETS)})")

    if shutil.which("gh") is None:
        sys.exit("GitHub CLI (gh) not found: install it from https://cli.github.com and run `gh auth login`.")

    for name in names:
        asset, marker = ASSETS[name]
        target = ROOT / marker
        if target.exists() and not args.force:
            print(f"{name}: already present ({target.relative_to(ROOT)}), skipping")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            print(f"{name}: downloading {asset} ...", flush=True)
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", asset,
                            "--dir", tmp], check=True)
            with zipfile.ZipFile(Path(tmp) / asset) as z:
                for member in z.namelist():                   # refuse paths that leave the repository
                    if Path(member).is_absolute() or ".." in Path(member).parts:
                        sys.exit(f"unexpected path in {asset}: {member}")
                z.extractall(ROOT)
        print(f"{name}: ready in {target.parent.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
