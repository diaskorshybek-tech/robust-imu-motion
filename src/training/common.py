"""Shared data sampling, augmentation and losses for all training stages."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .. import contracts as C
from ..faults.schedule import hold_fill
from ..geometry import yaw_matrix

ROOT_ORI = C.ori_slice(5)          # columns 63:72, root orientation in world
CTX = 32                           # extra history frames so a gap can start before the window


def load_split(path, keys=("imu", "leaf", "full", "red6", "vel", "contact")):
    d = np.load(path)
    out = {k: torch.from_numpy(np.ascontiguousarray(d[k])) for k in keys}
    out["seq_start"], out["seq_len"] = d["seq_start"], d["seq_len"]
    return out


def load_stats(path="data/processed/train_stats.npz"):
    s = np.load(path)
    mean, std = s["imu_mean"].copy(), s["imu_std"].copy()
    # root orientation is yaw-augmented during training: use yaw-invariant statistics
    mean[ROOT_ORI] = 0.0
    std[ROOT_ORI] = 0.6
    return torch.from_numpy(mean).float(), torch.from_numpy(std).float()


class WindowSampler:
    """Random fixed-length windows inside single sequences (never across boundaries)."""

    def __init__(self, data, length, seed):
        self.d, self.length = data, length
        starts = [np.arange(s, s + n - length + 1) for s, n in zip(data["seq_start"], data["seq_len"]) if n >= length]
        self.starts = torch.from_numpy(np.concatenate(starts))
        self.g = torch.Generator().manual_seed(seed)

    def sample(self, B, keys=("imu", "leaf", "full", "red6", "vel", "contact")):
        st = self.starts[torch.randint(len(self.starts), (B,), generator=self.g)]
        idx = st.view(-1, 1) + torch.arange(self.length).view(1, -1)
        return {k: self.d[k][idx] for k in keys}


def random_yaw(x, g):
    """Rotate the world about +Y: only the root's world orientation changes (all
    other packed entries and all targets are expressed in the root frame)."""
    B = x.shape[0]
    th = torch.rand(B, generator=g) * 2 * math.pi
    Ry = yaw_matrix(th).view(B, 1, 3, 3)
    R = x[..., ROOT_ORI].reshape(B, -1, 3, 3)
    x = x.clone()
    x[..., ROOT_ORI] = (Ry @ R).reshape(B, -1, 9)
    return x


def inject_gaps(x, g, lo=6, hi=30, p=0.5, overlap_from=CTX, min_onset=1):
    """One limb gap per window (prob p) overlapping frames [overlap_from, T).
    Returns hold-filled stream and observation mask."""
    B, T, _ = x.shape
    mask = torch.ones(B, T, C.N_SENSORS, dtype=torch.bool)
    sensor = torch.randint(0, 4, (B,), generator=g)
    length = torch.randint(lo, hi + 1, (B,), generator=g)
    lo_on = torch.clamp(overlap_from - length + 1, min=min_onset)
    onset = lo_on + (torch.rand(B, generator=g) * (T - lo_on).float()).long()
    use = torch.rand(B, generator=g) < p
    t = torch.arange(T).view(1, T)
    gap = (t >= onset.view(-1, 1)) & (t < (onset + length).view(-1, 1)) & use.view(-1, 1)
    mask[torch.arange(B), :, sensor] = ~gap
    return hold_fill(x, mask), mask


def inject_gaps_curriculum(x, g, max_len, overlap_from, min_onset):
    hi = int(max(6, min(30, round(max_len))))
    return inject_gaps(x, g, lo=6, hi=hi, p=1.0, overlap_from=overlap_from, min_onset=min_onset)


def pose_loss(out, tgt, reduce=True):
    l_leaf = (out["leaf"] - tgt["leaf"]).pow(2)
    l_full = (out["full"] - tgt["full"]).pow(2)
    l_rot = (out["red6"] - tgt["red6"]).pow(2)
    if not reduce:
        return 100 * l_leaf.mean(-1) + 100 * l_full.mean(-1) + 10 * l_rot.mean(-1)
    return 100 * l_leaf.mean() + 100 * l_full.mean() + 10 * l_rot.mean()


def velocity_loss(v_pred, v_true, ns=(1, 3, 9, C.WIN)):
    """TransPose L_vel: errors of velocities accumulated over n-frame chunks."""
    loss = 0.0
    T = v_pred.shape[1]
    for n in ns:
        m = T // n
        d = (v_pred[:, : m * n] - v_true[:, : m * n]).view(v_pred.shape[0], m, n, 3).sum(2)
        loss = loss + d.pow(2).mean()
    return loss


def cosine_lr(opt, it, total, base, warmup=100, floor=0.02):
    if it < warmup:
        f = (it + 1) / warmup
    else:
        f = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (it - warmup) / max(1, total - warmup)))
    for gr in opt.param_groups:
        gr["lr"] = base * f


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a")
        self.t0 = time.time()

    def log(self, **kw):
        kw["time_s"] = round(time.time() - self.t0, 1)
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()


def software_versions():
    import platform
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads()}
