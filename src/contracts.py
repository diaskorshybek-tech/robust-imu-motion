"""Shared interface contract (orchestrator package 01).

Every module imports its constants from here so producers and consumers agree on
tensor meanings.

Skeleton: SMPL-22 topology (SMPL joints 0-21; SMPL hand tips 22/23 do not exist
in the LAFAN1 source skeleton and are ignored by TransPose anyway).
World frame: +Y up, metres. Canonical rest pose: T-pose facing +Z, +X = body left
(SMPL convention), so identity rotations mean the T-pose.

Sensor order (TransPose ``ji_mask``): left forearm, right forearm, left shank,
right shank, head, pelvis. Pelvis is the root sensor.

Input packing (TransPose ``normalize_and_concat``), 72 numbers per frame:
  [0:18)  accelerations: leaf_acc - root_acc (5 sensors) and root_acc, all
          expressed in the root-sensor frame, divided by ACC_SCALE
  [18:72) orientations: R_root^T R_i (5 leaf sensors) then R_root (world),
          each 3x3 flattened row-major
A missing sensor i affects both blocks: acc [3i:3i+3] and ori [18+9i:18+9i+9].
"""
from __future__ import annotations

import numpy as np
import torch

FPS = 60
ACC_SCALE = 30.0          # TransPose config.acc_scale
VEL_SCALE = 3.0           # TransPose vel_scale (root velocity head output units)
PAST, FUTURE = 20, 5      # common pose window [t-20, t+5] (TransPose online default)
WIN = PAST + FUTURE + 1   # 26 frames; current frame at index PAST
GRAVITY_VEL = np.array([0.0, -0.018, 0.0], dtype=np.float32)  # m/frame, TransPose
CONTACT_PROB_THRESH = (0.5, 0.9)                                # TransPose fusion thresholds

N_JOINTS = 22
JOINT_NAMES = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle",
               "r_ankle", "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head",
               "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

# LAFAN1 joint name -> SMPL-22 index
LAFAN_TO_SMPL = {
    "Hips": 0, "LeftUpLeg": 1, "RightUpLeg": 2, "Spine": 3, "LeftLeg": 4, "RightLeg": 5,
    "Spine1": 6, "LeftFoot": 7, "RightFoot": 8, "Spine2": 9, "LeftToe": 10, "RightToe": 11,
    "Neck": 12, "LeftShoulder": 13, "RightShoulder": 14, "Head": 15, "LeftArm": 16,
    "RightArm": 17, "LeftForeArm": 18, "RightForeArm": 19, "LeftHand": 20, "RightHand": 21,
}

SENSOR_NAMES = ["l_forearm", "r_forearm", "l_shank", "r_shank", "head", "pelvis"]
SENSOR_JOINTS = [18, 19, 4, 5, 15, 0]       # segment whose orientation each IMU reads
FAULTABLE_SENSORS = [0, 1, 2, 3]            # limb IMUs; head and pelvis stay available
N_SENSORS = 6

LEAF = [7, 8, 12, 20, 21]                   # TransPose joint_set.leaf
FULL = list(range(1, N_JOINTS))             # non-root joints (21 -> 63 values)
REDUCED = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]  # TransPose joint_set.reduced
IGNORED = [0, 7, 8, 10, 11, 20, 21]         # TransPose joint_set.ignored within SMPL-22
SIP_JOINTS = [1, 2, 16, 17]                 # hips and shoulders (SIP error)
FEET = [7, 8]                               # ankles drive contact + support-foot velocity

N_IMU = 72
N_LEAF, N_FULL, N_RED = 3 * len(LEAF), 3 * len(FULL), 6 * len(REDUCED)   # 15, 63, 90


def acc_slice(i: int) -> slice:
    return slice(3 * i, 3 * i + 3)


def ori_slice(i: int) -> slice:
    return slice(18 + 9 * i, 18 + 9 * i + 9)


def sensor_feature_mask(sensor: int) -> np.ndarray:
    m = np.zeros(N_IMU, dtype=bool)
    m[acc_slice(sensor)] = True
    m[ori_slice(sensor)] = True
    return m


def pack_imu_np(acc: np.ndarray, ori: np.ndarray) -> np.ndarray:
    """acc (T,6,3) world m/s^2, ori (T,6,3,3) world -> (T,72) TransPose packing."""
    R_root = ori[:, 5]
    a = np.concatenate([acc[:, :5] - acc[:, 5:], acc[:, 5:]], 1)
    a = np.einsum("tsi,tij->tsj", a, R_root) / ACC_SCALE         # row vec @ R = R^T a
    o = np.concatenate([np.einsum("tji,tsjk->tsik", R_root, ori[:, :5]), ori[:, 5:]], 1)
    return np.concatenate([a.reshape(len(a), 18), o.reshape(len(o), 54)], 1).astype(np.float32)


def unpack_ori(x: torch.Tensor) -> torch.Tensor:
    """(...,72) -> (...,6,3,3) packed orientations (leaf relative to root, root world)."""
    return x[..., 18:].reshape(x.shape[:-1] + (6, 3, 3))


def unpack_acc(x: torch.Tensor) -> torch.Tensor:
    return x[..., :18].reshape(x.shape[:-1] + (6, 3))


def repack(acc: torch.Tensor, ori: torch.Tensor) -> torch.Tensor:
    return torch.cat([acc.flatten(-2), ori.flatten(-3)], -1)
