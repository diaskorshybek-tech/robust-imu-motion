"""Pose backbones (packages 07, 08), translation heads (09) and GRU repair (10).

Both pose backbones share the TransPose three-stage interface on the common
window [t-20, t+5] (26 frames):
  S1: imu(72)              -> leaf joint positions (15)
  S2: [leaf, imu] (87)     -> full joint positions (63)    (SMPL-22: 21 non-root joints)
  S3: [full, imu] (135)    -> reduced global 6D rotations (90)
Positions are root-relative in the root frame (metres); rotations are root-relative.
Input normalisation statistics are fitted on training subjects only (buffers).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .. import contracts as C
from ..geometry import matrix_to_r6d, r6d_to_matrix


class _Norm(nn.Module):
    def __init__(self, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(C.N_IMU) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer("std", torch.ones(C.N_IMU) if std is None else torch.as_tensor(std).float())

    def forward(self, x):
        return (x - self.mean) / self.std


class LSTMStage(nn.Module):
    """TransPose RNN block: Linear -> ReLU -> 2-layer biLSTM -> Linear."""

    def __init__(self, n_in, n_out, hidden, layers=2, bidirectional=True, dropout=0.1):
        super().__init__()
        self.lin_in = nn.Linear(n_in, hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if layers > 1 else 0.0)
        self.lin_out = nn.Linear(hidden * (2 if bidirectional else 1), n_out)

    def forward(self, x):
        h, _ = self.rnn(torch.relu(self.lin_in(x)))
        return self.lin_out(h)


class TransformerStage(nn.Module):
    """Compact temporal Transformer encoder: projection + learned positions + blocks."""

    def __init__(self, n_in, n_out, d=128, heads=4, layers=2, ff=256, dropout=0.1, win=C.WIN):
        super().__init__()
        self.lin_in = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.zeros(1, win, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.lin_out = nn.Linear(d, n_out)

    def forward(self, x):
        h = self.lin_in(x) + self.pos[:, : x.shape[1]]
        return self.lin_out(self.norm(self.enc(h)))


class PoseNet(nn.Module):
    def __init__(self, arch="transformer", stats=None, lstm_hidden=82, tf_d=128, tf_layers=2):
        super().__init__()
        self.arch = arch
        self.norm = _Norm(*(stats if stats is not None else (None, None)))
        if arch == "lstm":
            mk = lambda i, o: LSTMStage(i, o, lstm_hidden)
        else:
            mk = lambda i, o: TransformerStage(i, o, d=tf_d, layers=tf_layers)
        self.s1 = mk(C.N_IMU, C.N_LEAF)
        self.s2 = mk(C.N_LEAF + C.N_IMU, C.N_FULL)
        self.s3 = mk(C.N_FULL + C.N_IMU, C.N_RED)

    def forward(self, x):
        xn = self.norm(x)
        leaf = self.s1(xn)
        full = self.s2(torch.cat([leaf, xn], -1))
        red6 = self.s3(torch.cat([full, xn], -1))
        return {"leaf": leaf, "full": full, "red6": red6}


class TranslationHeads(nn.Module):
    """TransPose B1 (contact, biLSTM-64) and B2 (root velocity, causal LSTM).
    Identical architecture for both backbones; fitted to each backbone's predicted joints."""

    def __init__(self, stats=None, vel_hidden=128):
        super().__init__()
        self.norm = _Norm(*(stats if stats is not None else (None, None)))
        self.b1 = LSTMStage(C.N_LEAF + C.N_IMU, 2, 64, bidirectional=True)
        self.b2 = LSTMStage(C.N_FULL + C.N_IMU, 3, vel_hidden, bidirectional=False)

    def forward(self, x, pose):
        xn = self.norm(x)
        contact_logit = self.b1(torch.cat([pose["leaf"], xn], -1))
        vel = self.b2(torch.cat([pose["full"], xn], -1))
        return contact_logit, vel


class GRURepair(nn.Module):
    """Causal 2-layer GRU (128 hidden): [readings(72), mask(6), gap age(6)] -> 54
    (per sensor: 3 acceleration + 6D orientation). Outputs are residuals on the
    last-valid fill; observed sensors are copied exactly, repaired orientations are
    projected to valid rotations (Gram-Schmidt)."""

    def __init__(self, stats=None, hidden=128, layers=2):
        super().__init__()
        self.norm = _Norm(*(stats if stats is not None else (None, None)))
        self.gru = nn.GRU(C.N_IMU + 2 * C.N_SENSORS, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, 9 * C.N_SENSORS)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_fill, mask, age, h0=None):
        """x_fill: (B,T,72) stream with gaps already last-valid filled; mask (B,T,6)."""
        inp = torch.cat([self.norm(x_fill), mask.float(), age], -1)
        h, hT = self.gru(inp, h0)
        d = self.out(h).view(h.shape[0], h.shape[1], C.N_SENSORS, 9)
        acc = C.unpack_acc(x_fill)
        ori = C.unpack_ori(x_fill)
        acc_new = acc + d[..., :3] * 0.1                      # packed acc units (/ACC_SCALE)
        ori_new = r6d_to_matrix(matrix_to_r6d(ori) + d[..., 3:])
        obs = mask.unsqueeze(-1)
        acc_out = torch.where(obs, acc, acc_new)
        ori_out = torch.where(obs.unsqueeze(-1), ori, ori_new)
        return C.repack(acc_out, ori_out), hT


def count_params(m):
    return sum(p.numel() for p in m.parameters())
