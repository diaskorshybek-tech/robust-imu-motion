"""Train one pose backbone (LSTM or Transformer) and then fit its translation heads
(package 13). Both architectures with the same seed see identical batches,
identical outage augmentation and the same optimisation budget.

python -m src.training.train_pose --arch transformer --seed 0 --out runs/pose/transformer_s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .. import contracts as C
from ..models.nets import PoseNet, TranslationHeads, count_params
from .common import (CTX, Logger, WindowSampler, cosine_lr, inject_gaps, load_split, load_stats, pose_loss,
                     random_yaw, software_versions, velocity_loss)


def make_val(val, n=2048, seed=999):
    s = WindowSampler(val, CTX + C.WIN, seed)
    b = s.sample(n)
    g = torch.Generator().manual_seed(seed + 1)
    x_gap, _ = inject_gaps(b["imu"], g, p=1.0)
    crop = lambda t: t[:, CTX:]
    return {"clean": crop(b["imu"]), "gap": crop(x_gap), **{k: crop(v) for k, v in b.items() if k != "imu"}}


@torch.no_grad()
def validate(model, vb, heads=None):
    model.eval()
    res = {}
    for key in ("clean", "gap"):
        out = model(vb[key])
        sl = slice(C.PAST, C.PAST + 1)
        res[key] = float(pose_loss({k: v[:, sl] for k, v in out.items()},
                                   {k: vb[k][:, sl] for k in ("leaf", "full", "red6")}))
        if heads is not None:
            cl, vel = heads(vb[key], out)
            res[key + "_contact_bce"] = float(F.binary_cross_entropy_with_logits(cl, vb["contact"]))
            res[key + "_vel"] = float(velocity_loss(vel, vb["vel"]))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["lstm", "transformer"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--head_iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads_only", action="store_true",
                    help="resume after an interrupted heads stage: replay the pose-stage random draws, then fit heads")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.jsonl")

    stats = load_stats(f"{args.data}/train_stats.npz")
    train = load_split(f"{args.data}/train.npz")
    val = load_split(f"{args.data}/val.npz")
    vb = make_val(val)
    del val                                           # keep only the fixed validation windows in memory

    torch.manual_seed(args.seed)
    model = PoseNet(args.arch, stats)
    sampler = WindowSampler(train, CTX + C.WIN, seed=1000 + args.seed)   # identical batches across archs
    g_aug = torch.Generator().manual_seed(2000 + args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, t0 = float("inf"), time.time()
    if args.heads_only:      # identical RNG consumption to a full run, without training
        for it in range(args.iters):
            b = sampler.sample(args.batch)
            x = random_yaw(b["imu"], g_aug)
            inject_gaps(x, g_aug, p=0.5)
        recs = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
        best = min(r["select"] for r in recs if r.get("stage") == "pose_val")
        pose_time = max(r["time_s"] for r in recs if r.get("stage") in ("pose", "pose_val"))
    for it in range(0 if args.heads_only else args.iters):
        cosine_lr(opt, it, args.iters, args.lr)
        b = sampler.sample(args.batch)
        x = random_yaw(b["imu"], g_aug)
        x, _ = inject_gaps(x, g_aug, p=0.5)
        x = x[:, CTX:]
        tgt = {k: b[k][:, CTX:] for k in ("leaf", "full", "red6")}
        loss = pose_loss(model(x), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 50 == 0:
            log.log(stage="pose", it=it, loss=loss.item(), lr=opt.param_groups[0]["lr"])
        if (it + 1) % args.val_every == 0 or it + 1 == args.iters:
            v = validate(model, vb)
            sel = 0.5 * (v["clean"] + v["gap"])          # predeclared selection rule
            log.log(stage="pose_val", it=it + 1, **v, select=sel)
            if sel < best:
                best = sel
                torch.save(model.state_dict(), out / "pose_best.pt")
            print(f"[{args.arch} s{args.seed}] it {it + 1} loss {loss.item():.4f} val clean {v['clean']:.4f} "
                  f"gap {v['gap']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if not args.heads_only:
        pose_time = time.time() - t0

    # ---- translation heads fitted to this backbone's predicted joints (backbone frozen)
    model.load_state_dict(torch.load(out / "pose_best.pt"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(args.seed + 50)
    heads = TranslationHeads(stats)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=1e-4)
    t1 = time.time()
    for it in range(args.head_iters):
        cosine_lr(opt, it, args.head_iters, args.lr, warmup=50)
        b = sampler.sample(args.batch)
        x = random_yaw(b["imu"], g_aug)
        x, _ = inject_gaps(x, g_aug, p=0.5)
        x = x[:, CTX:]
        with torch.no_grad():
            pose = model(x)
        cl, vel = heads(x, pose)
        l_c = F.binary_cross_entropy_with_logits(cl, b["contact"][:, CTX:])
        l_v = velocity_loss(vel, b["vel"][:, CTX:])
        loss = l_c + l_v
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
        opt.step()
        if it % 50 == 0:
            log.log(stage="heads", it=it, loss=loss.item(), bce=float(l_c), vel=float(l_v))
    v = validate(model, vb, heads)
    log.log(stage="heads_val", **v)
    torch.save(heads.state_dict(), out / "heads.pt")
    meta = {"arch": args.arch, "seed": args.seed, "iters": args.iters, "head_iters": args.head_iters,
            "batch": args.batch, "lr": args.lr, "window": [C.PAST, C.FUTURE], "best_select": best,
            "pose_params": count_params(model), "head_params": count_params(heads),
            "pose_train_s": round(pose_time, 1), "head_train_s": round(time.time() - t1, 1),
            "heads_only_resume": args.heads_only,
            "selection_rule": "min over val checks of 0.5*(clean + hold-filled-gap) centre-frame pose loss, subject 4",
            "final_val": v, "software": software_versions()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("done", json.dumps({k: meta[k] for k in ("arch", "seed", "best_select", "pose_train_s")}), flush=True)


if __name__ == "__main__":
    main()
