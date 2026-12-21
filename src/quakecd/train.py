"""Train and evaluate the deep (Siamese U-Net) or hybrid (+ DIP branch) arm.

    python -m quakecd.train --config configs/deep.yaml --seed 0
    python -m quakecd.train --config configs/hybrid.yaml --seed 0 [--set train.fraction=0.25 experiment=hybrid_f25]

Protocol: train on the official train split, select the checkpoint with the best val pixel F1,
tune the decision threshold on val, then report test once, with D4 test-time augmentation and the
shared morphological post-processing (dip/classical.postprocess).
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from quakecd.data.dataset import KateCD, worker_init
from quakecd.dip.classical import postprocess
from quakecd.eval.metrics import Evaluator, scores_from_confusion
from quakecd.eval.runs import run_dir, save_config, save_eval, summary_line
from quakecd.models.siamese_unet import SiameseUNet
from quakecd.dip.features import CHANNELS
from quakecd.device import default_device, use_amp
from quakecd.paths import DATA


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def dice_bce(logits: torch.Tensor, target: torch.Tensor, w_dice: float = 1.0,
             pos_weight: float = 1.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + w_dice * dice.mean()


def _forward(model, batch, device, use_dip):
    pre, post = batch["pre"].to(device, non_blocking=True), batch["post"].to(device, non_blocking=True)
    dip = batch["dip"].to(device, non_blocking=True) if use_dip else None
    return model(pre, post, dip)


@torch.no_grad()
def predict_probs(model, loader, device, use_dip: bool, tta: bool) -> dict[int, np.ndarray]:
    model.eval()
    out = {}
    for b in loader:
        if not tta:
            with torch.autocast(device, dtype=torch.float16, enabled=use_amp(device)):
                p = torch.sigmoid(_forward(model, b, device, use_dip).float())
        else:
            p = 0
            for k in range(4):
                for flip in (False, True):
                    tb = {}
                    for key in ("pre", "post", "dip"):
                        if key in b:
                            x = torch.rot90(b[key], k, (2, 3))
                            tb[key] = torch.flip(x, (3,)) if flip else x
                    with torch.autocast(device, dtype=torch.float16, enabled=use_amp(device)):
                        y = torch.sigmoid(_forward(model, tb, device, use_dip).float())
                    y = torch.flip(y, (3,)) if flip else y
                    p = p + torch.rot90(y, -k, (2, 3))
            p = p / 8
        for idx, pi in zip(b["idx"].tolist(), p[:, 0].cpu().numpy()):
            out[idx] = pi
    return out


def quick_f1(probs: dict, masks: dict, thr: float) -> float:
    c = np.zeros(4, np.int64)
    for i, p in probs.items():
        pr, g = p >= thr, masks[i].astype(bool)
        tp = np.count_nonzero(pr & g)
        fp = np.count_nonzero(pr & ~g)
        fn = np.count_nonzero(~pr & g)
        c += (tp, fp, fn, pr.size - tp - fp - fn)
    return scores_from_confusion(*c)["f1"]


def evaluate(probs, masks, thr, cfg, post: bool):
    e = cfg["eval"]
    ev, preds = Evaluator(tile=e["tile"], tau=e["tau"], gsd_m=e["gsd_m"]), {}
    for i, p in probs.items():
        pr = p >= thr
        pr = postprocess(pr, **cfg["postprocess"]) if post else pr.astype(np.uint8)
        ev.update(pr, masks[i], key=f"{i:04d}")
        preds[f"{i:04d}"] = pr
    return ev, preds


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    for s in sets:
        key, val = s.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        node[leaf] = yaml.safe_load(val)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. train.epochs=5")
    ap.add_argument("--init", default=None,
                    help="start from these weights (a best.pth) instead of the ImageNet encoder, i.e. fine-tune")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best one available)")
    a = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(open(a.config)), a.set)
    seed_everything(a.seed)
    device = a.device or default_device()
    amp = use_amp(device)
    m, t, d = cfg["model"], cfg["train"], cfg["data"]
    use_dip = bool(m["dip"])

    common = dict(align=d["align"], dip=use_dip, cache=d["cache"])
    # data.train_root: train on another dataset in the data/raw layout (e.g. medbfs); val/test stay KATE-CD
    train_root = DATA / d["train_root"] if d.get("train_root") else None
    train_ds = KateCD("train", train=True, crop=t["crop"], jitter_strength=t["jitter"],
                      fraction=t.get("fraction", 1.0), seed=a.seed, root=train_root, **common)
    val_ds = KateCD("val", train=False, crop=None, **common)
    test_ds = KateCD("test", train=False, crop=None, **common)
    g = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(train_ds, t["batch_size"], shuffle=True, num_workers=t["workers"], drop_last=True,
                          worker_init_fn=worker_init, generator=g, pin_memory=device == "cuda",
                          persistent_workers=t["workers"] > 0)
    val_dl = DataLoader(val_ds, 4, num_workers=t["workers"])
    test_dl = DataLoader(test_ds, 4, num_workers=t["workers"])
    val_masks = {i: val_ds.__getitem__(k)["mask"][0].numpy() for k, i in enumerate(val_ds.ids)}
    test_masks = {i: test_ds.__getitem__(k)["mask"][0].numpy() for k, i in enumerate(test_ds.ids)}

    model = SiameseUNet(m["encoder"], "imagenet", dip_channels=len(CHANNELS) if use_dip else 0).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=True))
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc, "lr": t["lr"] * t["encoder_lr_mult"]},
                             {"params": rest, "lr": t["lr"]}], weight_decay=t["weight_decay"])
    frac = t.get("fraction", 1.0)
    if frac < 1.0:
        # Same number of optimiser steps as the full-data run, so a smaller training set is not
        # confounded with shorter training (data-efficiency study, RQ2).
        t["epochs"] = int(round(t["epochs"] / frac))
        t["val_every"] = int(round(t["val_every"] / frac))
    steps = t["epochs"] * len(train_dl)
    warm = len(train_dl) * t["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(device, enabled=amp)

    exp = cfg["experiment"]
    out = run_dir(exp, a.seed)
    cfg["run"] = {"device": device, "init": a.init}
    save_config(out, cfg)
    best, best_state, log = -1.0, None, []
    t0 = time.time()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        tot = 0.0
        for b in train_dl:
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                logits = _forward(model, b, device, use_dip)
            loss = dice_bce(logits.float(), b["mask"].to(device), t["dice_weight"], t["pos_weight"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        if epoch % t["val_every"] == 0 or epoch == t["epochs"]:
            probs = predict_probs(model, val_dl, device, use_dip, tta=False)
            f1 = quick_f1(probs, val_masks, 0.5)
            log.append({"epoch": epoch, "loss": tot / len(train_dl), "val_f1@0.5": f1})
            flag = ""
            if f1 > best:
                best, best_state, flag = f1, copy.deepcopy(model.state_dict()), " *"
            print(f"[{exp} s{a.seed}] ep {epoch:3d} loss {tot / len(train_dl):.4f} val F1 {f1:.4f}{flag} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    torch.save(best_state, out / "best.pth")
    (out / "train_log.yaml").write_text(yaml.safe_dump(log))

    val_probs = predict_probs(model, val_dl, device, use_dip, tta=t["tta"])
    grid = np.arange(0.10, 0.951, 0.05)
    thr = float(grid[int(np.argmax([quick_f1(val_probs, val_masks, x) for x in grid]))])
    test_probs = predict_probs(model, test_dl, device, use_dip, tta=t["tta"])
    for post in (False, True):
        tag = "" if not post else "_post"
        ev, _ = evaluate(val_probs, val_masks, thr, cfg, post)
        save_eval(out, f"val{tag}", ev, extra={"threshold": thr, "best_val_f1@0.5": best})
        ev, preds = evaluate(test_probs, test_masks, thr, cfg, post)
        rep = save_eval(out, f"test{tag}", ev, preds, extra={"threshold": thr})
        print(summary_line(f"{exp}/s{a.seed}/test{tag}", rep))
    np.savez_compressed(out / "probs_test.npz", **{f"{i:04d}": p.astype(np.float16) for i, p in test_probs.items()})


if __name__ == "__main__":
    main()
