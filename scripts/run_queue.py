"""Run every deep/hybrid experiment of the study, one after another, resuming where it stopped.

    python scripts/run_queue.py [--dry-run] [--only deep_f25 hybrid_f25]

A run is skipped if runs/<experiment>/seed<k>/metrics_test.json already exists, so the queue can be
interrupted and restarted at any time (or split across machines, e.g. a Kaggle notebook running
`--only` a subset). Logs go to runs/logs/<experiment>_s<k>.log.

Order = priority: seeds for the main table first, then the RQ2 ablations.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from quakecd.paths import ROOT, RUNS

SEEDS = (0, 1, 2)

# experiment name -> (config, overrides)
EXPERIMENTS = {
    # main comparison (RQ1/RQ2): full data
    "deep": ("configs/deep.yaml", []),
    "hybrid": ("configs/hybrid.yaml", []),
    # RQ2: data efficiency, does the DIP branch help more when labels are scarce?
    "deep_f25": ("configs/deep.yaml", ["train.fraction=0.25"]),
    "hybrid_f25": ("configs/hybrid.yaml", ["train.fraction=0.25"]),
    "deep_f50": ("configs/deep.yaml", ["train.fraction=0.5"]),
    "hybrid_f50": ("configs/hybrid.yaml", ["train.fraction=0.5"]),
    # RQ2: radiometric alignment ablation (inputs and DIP features computed without step 1)
    "deep_noalign": ("configs/deep.yaml", ["data.align=false"]),
    "hybrid_noalign": ("configs/hybrid.yaml", ["data.align=false", "data.cache=no_align"]),
    # best deep setting found on val (PR #2, Apple M2): whole 512 px tiles, no radiometric alignment.
    # Both arms on the same GPU, so the deep/hybrid comparison at this setting is not confounded by hardware.
    "hybrid_512_noalign": ("configs/hybrid.yaml", ["train.crop=512", "train.batch_size=4", "data.align=false",
                                                   "data.cache=no_align"]),
    "deep_512_noalign": ("configs/deep.yaml", ["train.crop=512", "train.batch_size=4", "data.align=false"]),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="experiment names to run (default: all, in order)")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = a.only or list(EXPERIMENTS)
    jobs = [(n, s) for s in a.seeds for n in names[:2]] + [(n, s) for n in names[2:] for s in a.seeds] \
        if not a.only else [(n, s) for s in a.seeds for n in names]   # seed-major: every arm gets seed 0 first
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    for name, seed in jobs:
        if (RUNS / name / f"seed{seed}" / "metrics_test.json").exists():
            print(f"skip  {name} s{seed} (done)", flush=True)
            continue
        cfg, sets = EXPERIMENTS[name]
        cmd = [sys.executable, "-m", "quakecd.train", "--config", cfg, "--seed", str(seed),
               "--set", f"experiment={name}", *sets]
        print(f"start {name} s{seed}: {' '.join(cmd[2:])}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        with open(RUNS / "logs" / f"{name}_s{seed}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'done ' if rc == 0 else 'FAIL '} {name} s{seed} rc={rc} ({(time.time() - t0) / 60:.1f} min)",
              flush=True)


if __name__ == "__main__":
    main()
