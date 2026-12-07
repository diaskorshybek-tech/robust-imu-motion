"""Online (windowed) inference, translation fusion and per-frame pose metrics.

Every output for frame t is a function of the repaired inputs in [t-20, t+5] only
(pose stages, contact and velocity heads are all reset per window). Sequence edges
are padded by repeating the first/last frame (TransPose online behaviour).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import contracts as C
from ..geometry import geodesic_deg
from ..models.kinematics import fk, gt_eval_local, reduced_to_local
from ..models.nets import GRURepair, PoseNet, TranslationHeads
from ..faults.schedule import gap_age, hold_fill
from ..training.common import load_stats

GRU_WARMUP = 40   # GRU restarts from zero state on the last 40 buffered frames when a gap opens


def load_system(pose_dir, arch, gru_path=None, data="data/processed"):
    stats = load_stats(f"{data}/train_stats.npz")
    pose = PoseNet(arch, stats)
    pose.load_state_dict(torch.load(f"{pose_dir}/pose_best.pt"))
    heads = TranslationHeads(stats)
    heads.load_state_dict(torch.load(f"{pose_dir}/heads.pt"))
    gru = None
    if gru_path is not None:
        gru = GRURepair(stats)
        gru.load_state_dict(torch.load(gru_path))
        gru.eval()
    return pose.eval(), heads.eval(), gru


def pad_seq(x):
    return torch.cat([x[:1].expand(C.PAST, -1), x, x[-1:].expand(C.FUTURE, -1)])


@torch.no_grad()
def run_windows(pose, heads, X, bs=2048):
    """X (N,26,72) windows -> outputs at the current frame (index PAST)."""
    keys = ("leaf", "full", "red6", "contact", "vel")
    outs = {k: [] for k in keys}
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        p = pose(xb)
        cl, v = heads(xb, p)
        for k in ("leaf", "full", "red6"):
            outs[k].append(p[k][:, C.PAST])
        outs["contact"].append(cl[:, C.PAST])
        outs["vel"].append(v[:, C.PAST])
    return {k: torch.cat(v) for k, v in outs.items()}


@torch.no_grad()
def run_sequence(pose, heads, x, bs=2048):
    xp = pad_seq(x)
    T = len(x)
    outs = []
    for i in range(0, T, bs):
        fr = torch.arange(i, min(T, i + bs))
        X = xp[fr.view(-1, 1) + torch.arange(C.WIN).view(1, -1)]
        outs.append(run_windows(pose, heads, X, bs))
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


@torch.no_grad()
def decode_and_score(red6, root_R, lrot_gt, bones):
    """Per-frame MPJPE (cm), mean global angular error and SIP error (deg), plus
    predicted root-relative joint positions (world orientation)."""
    loc_p = reduced_to_local(root_R, red6)
    loc_g = gt_eval_local(lrot_gt)
    gp, pp = fk(loc_p, bones)
    gg, pg = fk(loc_g, bones)
    pj = (pp - pg).norm(dim=-1) * 100                     # per-joint error (cm)
    mpjpe = pj.mean(-1)
    ang = geodesic_deg(gp, gg).mean(-1)
    sip = geodesic_deg(gp[:, C.SIP_JOINTS], gg[:, C.SIP_JOINTS]).mean(-1)
    return {"mpjpe": mpjpe, "ang": ang, "sip": sip, "pos": pp, "pos_gt": pg, "pj": pj}


def fused_velocity(contact_logit, vel, root_R, feet, feet_prev):
    """TransPose fusion. feet/feet_prev: (N,2,3) predicted ankle positions (root-relative,
    world orientation) at t and t-1. Support foot = most probable contact."""
    prob = 1 / (1 + np.exp(-contact_logit))
    sup = prob.argmax(1)
    n = np.arange(len(sup))
    b1 = feet_prev[n, sup] - feet[n, sup] + C.GRAVITY_VEL
    b2 = np.einsum("nij,nj->ni", root_R, vel * C.VEL_SCALE / C.FPS)
    lo, hi = C.CONTACT_PROB_THRESH
    w = np.clip((prob.max(1) - lo) / (hi - lo), 0, 1)[:, None]
    return b2 + w * (b1 - b2), prob


def integrate(v, joints, p0, floor_y):
    """Integrate fused velocities with TransPose's floor (penetration) clamp."""
    lowest = joints[:, [7, 8, 10, 11], 1].min(1)
    p = np.empty((len(v), 3))
    p[0] = p0
    for t in range(1, len(v)):
        p[t] = p[t - 1] + v[t]
        if p[t, 1] + lowest[t] < floor_y:
            p[t, 1] = floor_y - lowest[t]
    return p


@torch.no_grad()
def gru_fill(gru, x, sensor, onset, length):
    """Repair one gap with the GRU restarted on a bounded causal history.
    x: (T,72) clean stream. Returns (length,72) repaired frames for [onset, onset+length)."""
    s0 = max(0, onset - GRU_WARMUP)
    seg = x[s0:onset + length].unsqueeze(0).clone()
    mask = torch.ones(1, seg.shape[1], C.N_SENSORS, dtype=torch.bool)
    mask[0, onset - s0:, sensor] = False
    seg = hold_fill(seg, mask)
    rep, _ = gru(seg, mask, gap_age(mask))
    return rep[0, onset - s0:]


@torch.no_grad()
def gru_fill_batch(gru, segs, masks):
    rep, _ = gru(hold_fill(segs, masks), masks, gap_age(masks))
    return rep


def hold_fill_gap(x, sensor, onset, length):
    seg = x[onset:onset + length].clone()
    for sl in (C.acc_slice(sensor), C.ori_slice(sensor)):
        seg[:, sl] = x[onset - 1, sl]
    return seg
