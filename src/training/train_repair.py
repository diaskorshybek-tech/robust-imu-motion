"""GRU sensor repair: shared sensor-loss pretraining, then matched branches (package 14).

  R0 : sensor reconstruction loss, short-to-long gap curriculum (6 -> 30 frames)
  C  : R0 + continue with sensor loss + pose losses through the frozen LSTM backbone
  D  : R0 + continue with sensor loss + pose losses through the frozen Transformer
  E  : R0 + continue with sensor loss alone (same number of updates, same batches)

Sensor loss uses only injected gaps with known clean targets. Frozen backbones run in
eval mode with requires_grad=False; gradients reach the GRU through repaired inputs.

python -m src.training.train_repair --seed 0 --out runs/repair/s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .. import contracts as C
from ..faults.schedule import gap_age
from ..models.nets import GRURepair, PoseNet, count_params
from .common import (Logger, WindowSampler, cosine_lr, inject_gaps, inject_gaps_curriculum, load_split, load_stats,
                     pose_loss, random_yaw, software_versions)

HIST = 40                    # GRU history frames before the 26-frame pose window
CHUNK = HIST + C.WIN


def sensor_loss(rep, clean, mask, std):
    """Normalised acceleration MSE + rotation Frobenius MSE on missing readings only."""
    miss = (~mask).float()                                            # (B,T,6)
    n = miss.sum().clamp(min=1)
    a_r, a_c = C.unpack_acc(rep), C.unpack_acc(clean)
    a_std = C.unpack_acc(std.view(1, 1, -1)).view(1, 1, 6, 3)
    l_acc = (((a_r - a_c) / a_std).pow(2).mean(-1) * miss).sum() / n
    o_r, o_c = C.unpack_ori(rep), C.unpack_ori(clean)
    l_ori = ((o_r - o_c).pow(2).mean((-1, -2)) * miss).sum() / n
    return l_acc + 10 * l_ori, float(l_acc), float(l_ori)


def load_backbone(run_dir, arch, stats):
    m = PoseNet(arch, stats)
    m.load_state_dict(torch.load(Path(run_dir) / "pose_best.pt"))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def snapshot(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pose_root", default="runs/pose")
    ap.add_argument("--r0_iters", type=int, default=2000)
    ap.add_argument("--branch_iters", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--branches", default="E,C,D")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.jsonl")
    stats = load_stats(f"{args.data}/train_stats.npz")
    std = stats[1]
    train = load_split(f"{args.data}/train.npz")
    meta = {"seed": args.seed, "r0_iters": args.r0_iters, "branch_iters": args.branch_iters, "batch": args.batch,
            "history_frames": HIST, "software": software_versions()}

    # ------------------------------------------------------------------ R0 (shared)
    r0_path = out / "R0.pt"
    torch.manual_seed(args.seed)
    gru = GRURepair(stats)
    meta["gru_params"] = count_params(gru)
    if not r0_path.exists():
        sampler = WindowSampler(train, CHUNK, seed=3000 + args.seed)
        g = torch.Generator().manual_seed(4000 + args.seed)
        opt = torch.optim.AdamW(gru.parameters(), lr=args.lr, weight_decay=1e-4)
        t0 = time.time()
        for it in range(args.r0_iters):
            cosine_lr(opt, it, args.r0_iters, args.lr)
            max_len = 6 + 24 * min(1.0, it / (0.6 * args.r0_iters))         # curriculum
            b = sampler.sample(args.batch, keys=("imu",))
            clean = random_yaw(b["imu"], g)
            x_fill, mask = inject_gaps_curriculum(clean, g, max_len, overlap_from=HIST, min_onset=10)
            rep, _ = gru(x_fill, mask, gap_age(mask))
            loss, la, lo = sensor_loss(rep, clean, mask, std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
            opt.step()
            if it % 50 == 0:
                log.log(stage="R0", it=it, loss=loss.item(), acc=la, ori=lo, max_len=max_len)
            if it % 500 == 0:
                print(f"[repair s{args.seed}] R0 it {it} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        torch.save(gru.state_dict(), r0_path)
        meta["r0_train_s"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ branches
    backbones = {"C": ("lstm", f"{args.pose_root}/lstm_s{args.seed}"),
                 "D": ("transformer", f"{args.pose_root}/transformer_s{args.seed}"), "E": (None, None)}
    for br in args.branches.split(","):
        arch, run = backbones[br]
        torch.manual_seed(args.seed)
        gru = GRURepair(stats)
        gru.load_state_dict(torch.load(r0_path))
        bb = load_backbone(run, arch, stats) if arch else None
        frozen_before = snapshot(bb) if bb is not None else None
        gru_before = snapshot(gru)
        sampler = WindowSampler(train, CHUNK, seed=5000 + args.seed)      # same batches for C, D, E
        g = torch.Generator().manual_seed(6000 + args.seed)
        opt = torch.optim.AdamW(gru.parameters(), lr=0.5 * args.lr, weight_decay=1e-4)
        t0 = time.time()
        for it in range(args.branch_iters):
            cosine_lr(opt, it, args.branch_iters, 0.5 * args.lr, warmup=50)
            keys = ("imu", "leaf", "full", "red6")
            b = sampler.sample(args.batch, keys=keys)
            clean = random_yaw(b["imu"], g)
            x_fill, mask = inject_gaps(clean, g, lo=6, hi=30, p=1.0, overlap_from=HIST, min_onset=10)
            rep, _ = gru(x_fill, mask, gap_age(mask))
            loss, la, lo = sensor_loss(rep, clean, mask, std)
            l_pose = torch.zeros(())
            if bb is not None:
                pose = bb(rep[:, HIST:])
                l_pose = pose_loss(pose, {k: b[k][:, HIST:] for k in ("leaf", "full", "red6")})
                loss = loss + l_pose
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
            opt.step()
            if it % 50 == 0:
                log.log(stage=br, it=it, loss=loss.item(), acc=la, ori=lo, pose=float(l_pose))
            if it % 200 == 0:
                print(f"[repair s{args.seed}] {br} it {it} loss {loss.item():.4f} pose {float(l_pose):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        # verification: GRU changed, frozen backbone parameters/buffers unchanged
        changed = any(not torch.equal(gru_before[k], v) for k, v in gru.state_dict().items())
        frozen_ok = True if bb is None else all(torch.equal(frozen_before[k], v) for k, v in bb.state_dict().items())
        assert changed and frozen_ok, (br, changed, frozen_ok)
        torch.save(gru.state_dict(), out / f"{br}.pt")
        meta[f"{br}_train_s"] = round(time.time() - t0, 1)
        meta[f"{br}_checks"] = {"gru_params_changed": changed, "frozen_backbone_unchanged": frozen_ok,
                                "backbone": run}
    prev = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    prev.update(meta)
    (out / "meta.json").write_text(json.dumps(prev, indent=1))
    print("done repair seed", args.seed, flush=True)


if __name__ == "__main__":
    main()
