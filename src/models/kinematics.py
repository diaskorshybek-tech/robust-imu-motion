"""Pose decoding and forward kinematics (torch)."""
from __future__ import annotations

import torch

from .. import contracts as C
from ..geometry import r6d_to_matrix


def reduced_to_local(root_R: torch.Tensor, red6: torch.Tensor) -> torch.Tensor:
    """TransPose _reduced_glb_6d_to_full_local_mat for SMPL-22.

    root_R (N,3,3) measured pelvis orientation; red6 (N,90) root-relative global 6D
    rotations of the 15 reduced joints -> local rotations (N,22,3,3); ignored joints
    are identity and the root takes the measured orientation."""
    N = red6.shape[0]
    eye = torch.eye(3, dtype=red6.dtype, device=red6.device)
    glb = eye.repeat(N, C.N_JOINTS, 1, 1)
    glb[:, C.REDUCED] = r6d_to_matrix(red6.view(N, len(C.REDUCED), 6))
    local = torch.empty_like(glb)
    for j, p in enumerate(C.PARENTS):
        local[:, j] = glb[:, j] if p < 0 else glb[:, p].transpose(-1, -2) @ glb[:, j]
    local[:, C.IGNORED] = eye
    local[:, 0] = root_R
    return local


def fk(local: torch.Tensor, bones: torch.Tensor):
    """local (N,22,3,3), bones (22,3) T-pose offsets -> global rotations, positions
    (root at the origin, world orientation)."""
    glob, pos = [], []
    for j, p in enumerate(C.PARENTS):
        if p < 0:
            glob.append(local[:, j])
            pos.append(torch.zeros(local.shape[0], 3, dtype=local.dtype, device=local.device))
        else:
            glob.append(glob[p] @ local[:, j])
            pos.append(pos[p] + glob[p] @ bones[j])
    return torch.stack(glob, 1), torch.stack(pos, 1)


def gt_eval_local(lrot: torch.Tensor) -> torch.Tensor:
    """Ground-truth local rotations with ignored joints set to identity (TransPose evaluator)."""
    out = lrot.clone()
    root = out[:, 0].clone()
    out[:, C.IGNORED] = torch.eye(3, dtype=lrot.dtype)
    out[:, 0] = root
    return out
