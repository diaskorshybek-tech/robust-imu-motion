"""Build processed splits + manifests (packages 02 and 04).

Split policy (subject-disjoint, decided before windowing):
  train = subjects 1, 2, 3   validation = subject 4   test = subject 5 (final only)
Learned statistics (input normalisation, contact thresholds) use train only.

Usage:  python -m src.data.build_dataset --bvh_dir <lafan1 dir> --out data/processed
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import lafan as LF
from .. import contracts as C

SPLITS = {"train": [1, 2, 3], "val": [4], "test": [5]}
REF_TPOSE = "walk1_subject1.bvh"   # training-subject calibration T-pose (frame 0)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh_dir", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--manifest", default="data/manifests/splits/lafan1_splits.json")
    args = ap.parse_args()
    bvh_dir, out = Path(args.bvh_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = LF.read_bvh(bvh_dir / REF_TPOSE)
    L, off, _ = LF.lafan_to_smpl_local(ref)
    Cs = LF.compute_tpose_frames(L[0], off)
    np.save(out / "tpose_frames.npy", Cs)

    files = sorted(bvh_dir.glob("*.bvh"))
    manifest = {"dataset": "LAFAN1 (Ubisoft La Forge), CC BY-NC-ND 4.0",
                "source": "https://github.com/ubisoft/ubisoft-laforge-animation-dataset",
                "skeleton": "single retargeted skeleton shared by all subjects -> SMPL-22",
                "rate_hz": C.FPS, "source_rate_hz": LF.SRC_FPS, "resampling": "slerp x2 before differentiation",
                "split_rule": SPLITS, "tpose_reference": REF_TPOSE + " frame 0",
                "sensor_order": C.SENSOR_NAMES, "sequences": []}
    per_split = {k: [] for k in SPLITS}
    for f in files:
        d = LF.process_sequence(f, Cs)
        split = next(k for k, subs in SPLITS.items() if d["subject"] in subs)
        per_split[split].append(d)
        manifest["sequences"].append({"name": d["name"], "subject": d["subject"], "split": split,
                                      "frames_60hz": int(len(d["imu"])), "bvh_sha256": sha256(f)})
        print(f"{d['name']:32s} subj{d['subject']} {split:5s} T={len(d['imu'])}")

    for split, seqs in per_split.items():
        keys = ["imu", "leaf", "full", "red6", "vel", "contact"]
        if split != "train":
            keys += ["lrot", "pos", "acc_w", "ori_w"]
        arr = {k: np.concatenate([s[k] for s in seqs]) for k in keys}
        lens = np.array([len(s["imu"]) for s in seqs])
        arr["seq_start"] = np.concatenate([[0], np.cumsum(lens)[:-1]])
        arr["seq_len"] = lens
        arr["names"] = np.array([s["name"] for s in seqs])
        arr["bones"] = seqs[0]["bones"]
        arr["mounts"] = seqs[0]["mounts"]
        np.savez(out / f"{split}.npz", **arr)
        print(split, "frames", lens.sum(), "sequences", len(seqs), f"({lens.sum() / C.FPS / 60:.1f} min)")

    # learned statistics: training subjects only
    tr = np.load(out / "train.npz")
    stats = {"imu_mean": tr["imu"].mean(0), "imu_std": tr["imu"].std(0) + 1e-3}
    np.savez(out / "train_stats.npz", **stats)
    names = {s["name"] for s in manifest["sequences"]}
    subj = {}
    for s in manifest["sequences"]:
        subj.setdefault(s["split"], set()).add(s["subject"])
    assert not (subj["train"] & subj["val"]) and not (subj["train"] & subj["test"]) and not (subj["val"] & subj["test"])
    manifest["disjoint_subjects_verified"] = True
    manifest["n_sequences"] = len(names)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
