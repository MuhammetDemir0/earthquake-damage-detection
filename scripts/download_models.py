"""Download the pretrained demo models (deep and hybrid arm, seed 0) from the GitHub release.

    python scripts/download_models.py            # both arms
    python scripts/download_models.py deep       # one arm

The checkpoints (~100 MB each) are too large for git, so they live as assets of the release
`models-v1`. Each zip unpacks into the repository root: runs/<arm>/seed0/ (weights, config, tuned
threshold, metrics) and, for the hybrid arm, data/cache/default/stats.json (DIP feature statistics).

The repository is private, so the download needs GitHub access: install the GitHub CLI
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
ARMS = ("deep", "hybrid")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="*", choices=ARMS, help="arms to download (default: both)")
    ap.add_argument("--force", action="store_true", help="download even if the checkpoint already exists")
    args = ap.parse_args()
    args.arms = args.arms or list(ARMS)

    if shutil.which("gh") is None:
        sys.exit("GitHub CLI (gh) not found: install it from https://cli.github.com and run `gh auth login`.")

    for arm in args.arms:
        target = ROOT / "runs" / arm / "seed0" / "best.pth"
        if target.exists() and not args.force:
            print(f"{arm}: already present ({target.relative_to(ROOT)}), skipping")
            continue
        asset = f"quakecd-{arm}-seed0.zip"
        with tempfile.TemporaryDirectory() as tmp:
            print(f"{arm}: downloading {asset} ...", flush=True)
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", asset,
                            "--dir", tmp], check=True)
            with zipfile.ZipFile(Path(tmp) / asset) as z:
                for name in z.namelist():                     # refuse paths that leave the repository
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        sys.exit(f"unexpected path in {asset}: {name}")
                z.extractall(ROOT)
        print(f"{arm}: ready in runs/{arm}/seed0/")


if __name__ == "__main__":
    main()
