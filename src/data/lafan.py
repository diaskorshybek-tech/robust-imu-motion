"""LAFAN1 BVH -> SMPL-22 canonical skeleton at 60 Hz -> six virtual IMUs (package 04).

Pipeline per sequence
  1. Parse BVH (cm, Y-up, ZYX intrinsic Euler channels).
  2. Reorder joints to SMPL-22 order; resample 30 -> 60 Hz (slerp local rotations,
     linear root position) *before* any differentiation.
  3. Re-express rotations relative to a canonical T-pose (identity = T-pose facing
     +Z, +X left), so ignored joints at identity look neutral and rotation targets
     follow SMPL conventions.  L'_j = C_parent L_j C_j^T,  b_j = C_parent offset_j.
  4. Forward kinematics in world space (root translation included).
  5. Virtual sensors rigidly attached to segments: p_s = o_j + R_j d_s; orientation
     R_s = R_j (calibrated sensor, TransPose convention).  World acceleration by
     TransPose's smoothed second difference (k=4 at 60 Hz, h = 4/60 s); the signal
     is gravity-compensated (gravity never added, so never subtracted twice).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .. import contracts as C
from ..geometry import (euler_to_matrix, matrix_to_quat, quat_slerp, quat_to_matrix,
                        swing_rotation, matrix_to_r6d_np)

SRC_FPS = 30


# ----------------------------------------------------------------------------- BVH


def read_bvh(path):
    lines = Path(path).read_text().splitlines()
    names, parents, offsets, orders = [], [], [], []
    stack, i = [], 0
    has_pos = []
    while not lines[i].strip().startswith("MOTION"):
        tok = lines[i].strip().split()
        if not tok:
            i += 1
            continue
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names) - 1)
        elif tok[0] == "End":
            stack.append(None)
        elif tok[0] == "OFFSET" and stack and stack[-1] is not None and len(offsets) < len(names):
            offsets.append([float(v) for v in tok[1:4]])
        elif tok[0] == "CHANNELS":
            chans = tok[2:]
            rot = "".join(c[0].lower() for c in chans if c.endswith("rotation"))
            orders.append(rot)
            has_pos.append(any(c.endswith("position") for c in chans))
        elif tok[0] == "}":
            stack.pop()
        i += 1
    n_frames = int(lines[i + 1].split()[-1])
    data = np.array([[float(v) for v in l.split()] for l in lines[i + 3:i + 3 + n_frames]], dtype=np.float64)
    root_pos = data[:, :3]
    eul = data[:, 3:].reshape(n_frames, len(names), 3)
    assert all(o == orders[0] for o in orders), "mixed rotation orders"
    return dict(names=names, parents=parents, offsets=np.array(offsets), order=orders[0],
                root_pos=root_pos, euler=eul)


def lafan_to_smpl_local(bvh):
    """BVH local rotations (N,22,3,3) and offsets (22,3) in SMPL-22 order, metres."""
    idx = [bvh["names"].index(n) for n, _ in sorted(C.LAFAN_TO_SMPL.items(), key=lambda kv: kv[1])]
    L = euler_to_matrix(bvh["euler"], bvh["order"])[:, idx]
    off = bvh["offsets"][idx] / 100.0
    # sanity: parents must match SMPL topology
    par = [bvh["parents"][k] for k in idx]
    par = [-1 if p < 0 else idx.index(p) for p in par]
    assert par == C.PARENTS, (par, C.PARENTS)
    return L, off, bvh["root_pos"] / 100.0


def resample_2x(L, root):
    """30 Hz -> 60 Hz: slerp local rotations, linear root translation."""
    q = matrix_to_quat(L)                       # (N,J,4)
    n = len(q)
    out_q = np.empty((2 * n - 1,) + q.shape[1:])
    out_q[0::2] = q
    out_q[1::2] = quat_slerp(q[:-1], q[1:], 0.5)
    out_r = np.empty((2 * n - 1, 3))
    out_r[0::2] = root
    out_r[1::2] = 0.5 * (root[:-1] + root[1:])
    return quat_to_matrix(out_q), out_r


# --------------------------------------------------------------------- canonical T-pose

_UP, _DOWN = np.array([0, 1.0, 0]), np.array([0, -1.0, 0])
_LEFT, _RIGHT = np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])
_FOOT = np.array([0, -0.35, 1.0]) / np.linalg.norm([0, -0.35, 1.0])
# desired T-pose direction of bone j -> primary child; end joints copy the parent
TPOSE_DIR = {0: _UP, 1: _DOWN, 2: _DOWN, 3: _UP, 4: _DOWN, 5: _DOWN, 6: _UP, 7: _FOOT, 8: _FOOT,
             9: _UP, 12: _UP, 13: _LEFT, 14: _RIGHT, 16: _LEFT, 17: _RIGHT, 18: _LEFT, 19: _RIGHT}
PRIMARY_CHILD = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16,
                 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}


def global_from_local(L):
    G = np.empty_like(L)
    for j, p in enumerate(C.PARENTS):
        G[:, j] = L[:, j] if p < 0 else G[:, p] @ L[:, j]
    return G


def compute_tpose_frames(L_ref, offsets):
    """Per-joint constant rotations C_j (BVH-local -> canonical world at T-pose).

    Built from a reference standing frame: remove root heading, then swing each
    bone onto its T-pose direction while keeping the twist observed in the data
    (so hinge axes and anterior directions stay anatomically meaningful)."""
    G = global_from_local(L_ref[None])[0]                 # (22,3,3)
    # heading: body-forward = cross(left, up) where left = l_hip - r_hip in world
    lhip, rhip = G[0] @ offsets[1], G[0] @ offsets[2]
    left = lhip - rhip
    left[1] = 0
    left /= np.linalg.norm(left)
    fwd = np.cross(left, _UP)
    yaw = np.arctan2(fwd[0], fwd[2])
    c, s = np.cos(-yaw), np.sin(-yaw)
    Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    G = Y[None] @ G
    Cs = np.zeros((C.N_JOINTS, 3, 3))
    for j in range(C.N_JOINTS):
        if j in PRIMARY_CHILD:
            child_local = offsets[PRIMARY_CHILD[j]]
            d = TPOSE_DIR[j]
        else:  # end joint: use its own local x axis, direction of the parent bone
            child_local = np.array([1.0, 0, 0])
            d = TPOSE_DIR[C.PARENTS[j]]
        cur = G[j] @ (child_local / np.linalg.norm(child_local))
        Cs[j] = swing_rotation(cur, d) @ G[j]
    return Cs


def canonicalize(L, Cs):
    """L'_j = C_parent L_j C_j^T (root: L_0 C_0^T)."""
    out = np.empty_like(L)
    for j, p in enumerate(C.PARENTS):
        left = np.eye(3) if p < 0 else Cs[p]
        out[:, j] = left[None] @ L[:, j] @ Cs[j].T[None]
    return out


def tpose_bones(offsets, Cs):
    b = np.zeros_like(offsets)
    for j, p in enumerate(C.PARENTS):
        if p >= 0:
            b[j] = Cs[p] @ offsets[j]
    return b


def fk(Lc, bones, root):
    """Canonical local rotations (T,22,3,3) -> global rotations and joint positions."""
    G = np.empty_like(Lc)
    P = np.empty(Lc.shape[:2] + (3,))
    for j, p in enumerate(C.PARENTS):
        if p < 0:
            G[:, j] = Lc[:, j]
            P[:, j] = root
        else:
            G[:, j] = G[:, p] @ Lc[:, j]
            P[:, j] = P[:, p] + np.einsum("tij,j->ti", G[:, p], bones[j])
    return G, P


# ------------------------------------------------------------------------ virtual IMUs


def sensor_mount_offsets(bones):
    """Body-frame mounting offsets d_s (canonical T-pose frame, metres)."""
    return np.stack([
        0.7 * bones[20] + np.array([0, 0.03, 0]),   # left forearm, dorsal side near wrist
        0.7 * bones[21] + np.array([0, 0.03, 0]),   # right forearm
        0.6 * bones[7] + np.array([0, 0, 0.05]),    # left shank, front of shin
        0.6 * bones[8] + np.array([0, 0, 0.05]),    # right shank
        np.array([0, 0.10, 0.05]),                  # head (forehead/top)
        np.array([0, 0.00, -0.10]),                 # pelvis (lower back)
    ])


def synth_acc(p, n=4, fps=C.FPS):
    """TransPose _syn_acc: smoothed second difference of positions (T,...,3), m/s^2."""
    T = len(p)
    acc = np.zeros_like(p)
    acc[1:-1] = (p[:-2] + p[2:] - 2 * p[1:-1]) * fps ** 2
    if T > 2 * n:
        acc[n:-n] = (p[:-2 * n] + p[2 * n:] - 2 * p[n:-n]) * fps ** 2 / n ** 2
    return acc


def synth_imu(G, P, mounts):
    oriS = G[:, C.SENSOR_JOINTS]                                   # (T,6,3,3)
    posS = P[:, C.SENSOR_JOINTS] + np.einsum("tsij,sj->tsi", oriS, mounts)
    return synth_acc(posS), oriS, posS


def contact_labels(P, thresh=0.008):
    """Heuristic foot contact: ankle displacement < thresh m/frame at 60 Hz."""
    v = np.zeros((len(P), 2))
    v[1:] = np.linalg.norm(P[1:, C.FEET] - P[:-1, C.FEET], axis=-1)
    v[0] = v[1]
    return (v < thresh).astype(np.float32)


def build_targets(G, P):
    """Root-relative targets in the root frame (TransPose conventions)."""
    Rr = G[:, 0]
    rel = np.einsum("tji,tkj->tki", Rr, P - P[:, :1])               # R_root^T (p - p_root)
    leaf = rel[:, C.LEAF].reshape(len(P), -1)
    full = rel[:, C.FULL].reshape(len(P), -1)
    red = np.einsum("tji,tkjl->tkil", Rr, G[:, C.REDUCED])           # R_root^T G_j
    red6 = matrix_to_r6d_np(red).reshape(len(P), -1)
    vel = np.zeros((len(P), 3))
    vel[1:] = P[1:, 0] - P[:-1, 0]                                   # m/frame, world
    vel[0] = vel[1]
    vel_root = np.einsum("tji,tj->ti", Rr, vel) * C.FPS / C.VEL_SCALE  # root frame, scaled
    return leaf, full, red6, vel_root


def process_sequence(path, Cs):
    bvh = read_bvh(path)
    L, off, root = lafan_to_smpl_local(bvh)
    L, root = resample_2x(L, root)
    Lc = canonicalize(L, Cs)
    bones = tpose_bones(off, Cs)
    G, P = fk(Lc, bones, root)
    mounts = sensor_mount_offsets(bones)
    acc, ori, posS = synth_imu(G, P, mounts)
    x = C.pack_imu_np(acc, ori)
    leaf, full, red6, vel_root = build_targets(G, P)
    name = Path(path).stem
    subject = int(re.search(r"subject(\d)", name).group(1))
    return dict(name=name, subject=subject, imu=x, leaf=leaf.astype(np.float32),
                full=full.astype(np.float32), red6=red6.astype(np.float32),
                vel=vel_root.astype(np.float32), contact=contact_labels(P),
                lrot=Lc.astype(np.float32), pos=P.astype(np.float32),
                acc_w=acc.astype(np.float32), ori_w=ori.astype(np.float32),
                bones=bones.astype(np.float32), mounts=mounts.astype(np.float32))
