"""DIP-IMU real-sensor adapter (package 05) -> the same split format as LAFAN1.

STATUS: implemented against the published DIP-IMU pickle layout and TransPose's
preprocessing, verified only on synthetic fixtures. The dataset is registration-
gated (https://dip.is.tue.mpg.de) and was not available in the build environment,
so no real clip has been checked yet. Run it where the data is licensed:

  python -m src.data.dip_adapter --dip_root /path/DIP_IMU --subjects s_09 s_10 --out data/processed/dip_test.npz
  python -m src.evaluation.evaluate --test data/processed/dip_test.npz --schedule data/manifests/faults/dip_faults.json \
      --out runs/evaluation_dip

Differences from TransPose's DIP preprocessing, on purpose:
  * native gaps (NaN readings) are kept as an explicit validity mask and filled
    causally (last valid sample) instead of with future samples;
  * DIP has no global translation, so trajectory metrics are reported unavailable
    (root positions stored as NaN), never as zeros.
Sensor order: DIP indices [7, 8, 11, 12, 0, 2] = left/right wrist (forearm), left/right
knee (shank), head, pelvis = this project's order. SMPL joints 0-21 are used.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from .. import contracts as C
from .lafan import contact_labels  # noqa: F401  (contacts unavailable without translation)

DIP_IMU_MASK = [7, 8, 11, 12, 0, 2]


def axis_angle_to_matrix(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-8)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def causal_fill(a, valid):
    out = a.copy()
    for t in range(1, len(a)):
        bad = ~valid[t]
        out[t, bad] = out[t - 1, bad]
    return out


def convert_clip(path, trim=6):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    acc = d["imu_acc"][:, DIP_IMU_MASK].astype(np.float64)
    ori = d["imu_ori"][:, DIP_IMU_MASK].astype(np.float64)
    pose = d["gt"].astype(np.float64)
    acc, ori, pose = acc[trim:-trim], ori[trim:-trim], pose[trim:-trim]
    valid = ~(np.isnan(acc).any(-1) | np.isnan(ori).any((-1, -2)))          # native validity (T,6)
    if not valid[0].all() or np.isnan(pose).any():
        return None                                                          # cannot start without a reading
    acc, ori = causal_fill(acc, valid), causal_fill(ori, valid)
    lrot = axis_angle_to_matrix(pose.reshape(-1, 24, 3))[:, :C.N_JOINTS]
    return dict(imu=C.pack_imu_np(acc, ori), lrot=lrot.astype(np.float32), valid=valid,
                acc_w=acc.astype(np.float32), ori_w=ori.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dip_root", required=True)
    ap.add_argument("--subjects", nargs="+", default=["s_09", "s_10"])
    ap.add_argument("--bones_from", default="data/processed/test.npz")
    ap.add_argument("--out", default="data/processed/dip_test.npz")
    args = ap.parse_args()
    clips, names = [], []
    for s in args.subjects:
        for p in sorted(Path(args.dip_root, s).glob("*.pkl")):
            c = convert_clip(p)
            if c is not None:
                clips.append(c)
                names.append(f"{s}_{p.stem}")
    ref = np.load(args.bones_from)
    lens = np.array([len(c["imu"]) for c in clips])
    arr = {k: np.concatenate([c[k] for c in clips]) for k in ("imu", "lrot", "valid", "acc_w", "ori_w")}
    T = lens.sum()
    from ..models.kinematics import fk
    import torch
    _, pos = fk(torch.from_numpy(arr["lrot"]), torch.from_numpy(ref["bones"]))
    arr["pos"] = pos.numpy().astype(np.float32)            # root-relative; translation unavailable
    arr["pos_root_valid"] = np.zeros(T, dtype=bool)
    arr["contact"] = np.full((T, 2), np.nan, dtype=np.float32)
    arr.update(seq_start=np.concatenate([[0], np.cumsum(lens)[:-1]]), seq_len=lens, names=np.array(names),
               bones=ref["bones"], mounts=ref["mounts"])
    np.savez(args.out, **arr)
    print(f"{len(clips)} clips, {T} frames -> {args.out}")


if __name__ == "__main__":
    main()
