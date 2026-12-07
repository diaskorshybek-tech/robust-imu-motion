"""Replayable limb-IMU outages and causal (last-valid) fill (package 06).

A trial = (sequence, sensor, onset, length). One 6-30 frame gap (100-500 ms at
60 Hz) in one limb IMU; head and pelvis stay available. The schedule is generated
once per split from a seed, saved with its SHA-256, and replayed for every variant
and seed so all comparisons are paired.

Fill policy at sequence start: a gap never starts before frame 1 (there is always
a last valid reading); trials keep >= 60 frames of clean history before onset.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from .. import contracts as C

GAP_LENGTHS = [6, 12, 18, 24, 30]
RECOVERY = 30                 # first 0.5 s after the sensor returns


def make_schedule(seq_lens, seed=2026, block=150, min_history=60):
    rng = np.random.default_rng(seed)
    combos = [(s, L) for s in C.FAULTABLE_SENSORS for L in GAP_LENGTHS]
    trials, k = [], 0
    order = rng.permutation(len(combos))
    for si, T in enumerate(seq_lens):
        for b in range(min_history, T - block, block):
            if k % len(combos) == 0 and k > 0:
                order = rng.permutation(len(combos))
            s, L = combos[order[k % len(combos)]]
            hi = b + block - L - RECOVERY - C.FUTURE - 1
            onset = int(rng.integers(b, hi + 1))
            trials.append({"seq": si, "sensor": int(s), "onset": onset, "length": int(L)})
            k += 1
    return trials


def schedule_hash(trials):
    return hashlib.sha256(json.dumps(trials, sort_keys=True).encode()).hexdigest()


def save_schedule(trials, path, meta):
    obj = dict(meta, n_trials=len(trials), sha256=schedule_hash(trials), trials=trials)
    with open(path, "w") as f:
        json.dump(obj, f)
    return obj["sha256"]


# ------------------------------------------------------------------ causal fill (torch)


def hold_fill(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Last-valid (zero-order hold) fill in the packed representation.

    x: (B,T,72) clean-or-corrupted packed stream; mask: (B,T,6) bool, True = observed.
    Missing readings take the most recent observed value of the same sensor; only
    past samples are used (changing future readings cannot affect the fill)."""
    B, T, _ = x.shape
    out = x.clone()
    idx = torch.arange(T, device=x.device).view(1, T, 1).expand(B, T, C.N_SENSORS)
    last = torch.where(mask, idx, torch.zeros_like(idx))
    last = torch.cummax(last, dim=1).values                      # index of last observation
    for s in range(C.N_SENSORS):
        m = ~mask[..., s]
        if not m.any():
            continue
        src = last[..., s]                                       # (B,T)
        for sl in (C.acc_slice(s), C.ori_slice(s)):
            feat = x[..., sl]
            g = torch.gather(feat, 1, src.unsqueeze(-1).expand(-1, -1, feat.shape[-1]))
            out[..., sl] = torch.where(m.unsqueeze(-1), g, feat)
    return out


def gap_age(mask: torch.Tensor, cap: float = 60.0) -> torch.Tensor:
    """Frames since the last observation per sensor (0 when observed), /30, capped."""
    B, T, S = mask.shape
    idx = torch.arange(T, device=mask.device).view(1, T, 1).expand(B, T, S)
    last = torch.cummax(torch.where(mask, idx, torch.zeros_like(idx)), dim=1).values
    age = (idx - last).float().clamp(max=cap)
    return age / 30.0


def random_gap_mask(B, T, lo, hi, generator=None, p=1.0, min_onset=1, latest_onset=None, device="cpu"):
    """One limb gap per sample (with probability p). Returns mask (B,T,6) and
    (sensor, onset, length) tensors; length uniform in [lo, hi]."""
    g = generator
    mask = torch.ones(B, T, C.N_SENSORS, dtype=torch.bool, device=device)
    sensor = torch.randint(0, len(C.FAULTABLE_SENSORS), (B,), generator=g)
    length = torch.randint(lo, hi + 1, (B,), generator=g)
    latest = T - 1 if latest_onset is None else latest_onset
    onset = min_onset + (torch.rand(B, generator=g) * (latest - min_onset + 1)).long()
    use = torch.rand(B, generator=g) < p
    t = torch.arange(T).view(1, T)
    gap = (t >= onset.view(-1, 1)) & (t < (onset + length).view(-1, 1)) & use.view(-1, 1)
    for b in range(B):
        mask[b, :, C.FAULTABLE_SENSORS[int(sensor[b])]] &= ~gap[b].to(device)
    return mask, sensor, onset, length, use


def load_or_make_schedule(path, seq_lens, names, seed=2026):
    """Generate the held-out schedule once; afterwards always replay the saved file."""
    from pathlib import Path
    p = Path(path)
    if p.exists():
        obj = json.loads(p.read_text())
        assert schedule_hash(obj["trials"]) == obj["sha256"], "fault manifest was modified"
        assert obj["seq_lens"] == list(seq_lens), "schedule was built for different sequences"
        return obj
    trials = make_schedule(seq_lens, seed=seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {"split": "test", "seed": seed, "gap_lengths_frames": GAP_LENGTHS, "recovery_frames": RECOVERY,
            "sensors": [C.SENSOR_NAMES[s] for s in C.FAULTABLE_SENSORS], "seq_names": list(names),
            "seq_lens": list(seq_lens), "rate_hz": C.FPS}
    save_schedule(trials, p, meta)
    return json.loads(p.read_text())
