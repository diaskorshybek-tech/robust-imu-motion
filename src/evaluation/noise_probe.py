"""Robustness probe (not a substitute for real-IMU testing): clean-trained backbones on
held-out sequences whose virtual IMUs are corrupted with realistic error sources.

  accelerometer: white noise sigma_a per axis + constant per-sensor bias
  orientation:   per-frame jitter (sigma_r) + constant per-sensor mounting misalignment
Noise is applied to world-frame readings before pelvis-frame packing, as a real
sensor would produce it.

python -m src.evaluation.noise_probe --seed 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .. import contracts as C
from ..geometry import quat_to_matrix
from . import online as O

LEVELS = {"none": (0, 0, 0, 0), "mild": (0.2, 0.05, 1.0, 3.0), "strong": (0.5, 0.15, 2.0, 8.0)}  # sig_a, bias, sig_r deg, mis deg


def small_rot(rng, n, deg):
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
    ang = np.deg2rad(rng.normal(size=(n, 1)) * deg)
    q = np.concatenate([np.cos(ang / 2), ax * np.sin(ang / 2)], -1)
    return quat_to_matrix(q)


def corrupt(acc, ori, level, rng):
    sa, sb, sr, sm = LEVELS[level]
    T = len(acc)
    acc = acc + rng.normal(size=acc.shape) * sa + rng.normal(size=(1, 6, 3)) * sb
    mis = small_rot(rng, 6, sm) if sm > 0 else np.tile(np.eye(3), (6, 1, 1))
    jit = small_rot(rng, T * 6, sr).reshape(T, 6, 3, 3) if sr > 0 else np.eye(3)
    ori = ori @ mis[None] @ jit
    return acc, ori


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/noise_probe.json")
    args = ap.parse_args()
    torch.set_num_threads(2)
    npz = np.load("data/processed/test.npz")
    d = {k: npz[k] for k in ("acc_w", "ori_w", "lrot", "seq_start", "seq_len", "bones")}   # read each array once
    bones = torch.from_numpy(d["bones"])
    res = {"levels": {k: dict(zip(["acc_sigma_ms2", "acc_bias_sigma_ms2", "ori_jitter_deg", "mount_misalign_deg"], v))
                      for k, v in LEVELS.items()}, "seed": args.seed}
    for arch in ("lstm", "transformer"):
        pose, heads, _ = O.load_system(f"runs/pose/{arch}_s{args.seed}", arch)
        for level in LEVELS:
            rng = np.random.default_rng(123)
            mp, an, sp = [], [], []
            for i in range(len(d["seq_len"])):
                s, n = int(d["seq_start"][i]), int(d["seq_len"][i])
                a, o = corrupt(d["acc_w"][s:s + n].astype(np.float64), d["ori_w"][s:s + n].astype(np.float64), level, rng)
                x = torch.from_numpy(C.pack_imu_np(a, o))
                out = O.run_sequence(pose, heads, x)
                Rr = x[:, C.ori_slice(5)].reshape(-1, 3, 3)
                # decode with the *measured* (noisy) pelvis orientation, as a deployed system would
                sc = O.decode_and_score(out["red6"], Rr, torch.from_numpy(d["lrot"][s:s + n]), bones)
                mp.append(sc["mpjpe"].numpy())
                an.append(sc["ang"].numpy())
                sp.append(sc["sip"].numpy())
            res[f"{arch}_{level}"] = {"mpjpe_cm": float(np.concatenate(mp).mean()), "ang_deg": float(np.concatenate(an).mean()),
                                      "sip_deg": float(np.concatenate(sp).mean())}
            print(arch, level, res[f"{arch}_{level}"], flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
