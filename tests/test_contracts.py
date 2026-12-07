"""Acceptance checks for packages 01, 04, 06, 07-10 and 12 (fixtures only, CPU, seconds).

Run:  python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import contracts as C                                   # noqa: E402
from src.data import lafan as LF                                 # noqa: E402
from src.evaluation import online as O                           # noqa: E402
from src.faults.schedule import gap_age, hold_fill, make_schedule, schedule_hash, RECOVERY  # noqa: E402
from src.geometry import euler_to_matrix, r6d_to_matrix         # noqa: E402
from src.models.kinematics import fk, reduced_to_local           # noqa: E402
from src.models.nets import GRURepair, PoseNet, TranslationHeads  # noqa: E402

torch.manual_seed(0)
BONES = np.load(Path(__file__).resolve().parents[1] / "data/processed/test.npz")["bones"]


def tiny_sequence(T=120, root_acc=np.zeros(3)):
    """Identity rotations (T-pose) and known root motion p(t) = 0.5 a t^2."""
    Lc = np.tile(np.eye(3), (T, C.N_JOINTS, 1, 1))
    t = np.arange(T)[:, None] / C.FPS
    root = np.array([0, 0.9, 0]) + 0.5 * root_acc[None] * t ** 2
    G, P = LF.fk(Lc, BONES.astype(np.float64), root)
    return G, P


def test_static_and_known_acceleration():
    G, P = tiny_sequence()
    acc, ori, _ = LF.synth_imu(G, P, LF.sensor_mount_offsets(BONES))
    assert np.abs(acc).max() < 1e-9                                # static T-pose -> zero acceleration
    a = np.array([1.0, 0.0, -2.0])
    G, P = tiny_sequence(root_acc=a)
    acc, ori, _ = LF.synth_imu(G, P, LF.sensor_mount_offsets(BONES))
    assert np.allclose(acc[1:-1], a, atol=1e-6)                    # root translation is included
    x = C.pack_imu_np(acc, ori)
    assert np.allclose(x[1:-1, :15], 0, atol=1e-7)                 # leaf acc relative to root = 0
    assert np.allclose(x[1:-1, 15:18], a / C.ACC_SCALE, atol=1e-7)  # root acc in root frame (identity)
    assert np.allclose(x[:, 18:63].reshape(-1, 5, 3, 3), np.eye(3))  # relative orientations identity


def test_rotating_offset_centripetal():
    """Pelvis spinning about +Y at w rad/s: sensor at radius r feels w^2 r towards the axis."""
    T, w = 240, 2.0
    th = w * np.arange(T) / C.FPS
    Lc = np.tile(np.eye(3), (T, C.N_JOINTS, 1, 1))
    c, s = np.cos(th), np.sin(th)
    Lc[:, 0] = np.stack([c, 0 * c, s, 0 * c, 1 + 0 * c, 0 * c, -s, 0 * c, c], -1).reshape(T, 3, 3)
    G, P = LF.fk(Lc, BONES.astype(np.float64), np.tile([0, 0.9, 0], (T, 1)))
    acc, _, posS = LF.synth_imu(G, P, LF.sensor_mount_offsets(BONES))
    r = np.linalg.norm(posS[:, 5, [0, 2]] - P[:, 0, [0, 2]], axis=-1)
    mag = np.linalg.norm(acc[10:-10, 5], axis=-1)
    # k=4 smoothed second difference attenuates by sinc^2-like factor; allow 3 %
    assert np.allclose(mag, w ** 2 * r[10:-10], rtol=0.03)


def test_dropped_sensor_affects_both_blocks():
    for s in C.FAULTABLE_SENSORS:
        m = C.sensor_feature_mask(s)
        assert m.sum() == 12 and m[:18].sum() == 3 and m[18:].sum() == 9


def test_hold_fill_causal_and_passthrough():
    x = torch.randn(2, 50, 72)
    mask = torch.ones(2, 50, 6, dtype=torch.bool)
    mask[:, 20:32, 1] = False
    f = hold_fill(x, mask)
    keep = torch.ones(72, dtype=torch.bool)
    keep[torch.from_numpy(C.sensor_feature_mask(1))] = False
    assert torch.equal(f[..., keep], x[..., keep])                 # other sensors untouched
    assert torch.equal(f[:, :20], x[:, :20]) and torch.equal(f[:, 32:], x[:, 32:])
    assert torch.equal(f[:, 25, C.acc_slice(1)], x[:, 19, C.acc_slice(1)])
    x2 = x.clone()
    x2[:, 33:] += 5.0                                              # change the future
    assert torch.equal(hold_fill(x2, mask)[:, :33], f[:, :33])
    assert torch.allclose(gap_age(mask)[0, 25, 1], torch.tensor(6 / 30.0))


def test_gru_passthrough_valid_rotation_and_causality():
    gru = GRURepair()
    torch.nn.init.normal_(gru.out.weight, std=0.1)                 # non-trivial output
    T = 60
    R = r6d_to_matrix(torch.randn(1, T, 6, 6))
    x = torch.cat([torch.randn(1, T, 18) * 0.1, R.reshape(1, T, 54)], -1)
    mask = torch.ones(1, T, 6, dtype=torch.bool)
    mask[0, 30:50, 2] = False
    xf = hold_fill(x, mask)
    rep, _ = gru(xf, mask, gap_age(mask))
    obs = ~torch.from_numpy(C.sensor_feature_mask(2))
    assert torch.equal(rep[..., obs], x[..., obs])                  # observed copied exactly
    assert torch.equal(rep[:, :30], x[:, :30]) and torch.equal(rep[:, 50:], x[:, 50:])
    Rg = C.unpack_ori(rep)[0, 30:50, 2]
    assert torch.allclose(Rg @ Rg.transpose(-1, -2), torch.eye(3).expand(20, 3, 3), atol=1e-5)
    assert torch.allclose(torch.det(Rg), torch.ones(20), atol=1e-5)
    assert torch.isfinite(rep).all()
    x2 = x.clone()
    x2[:, 40:] += 3.0
    rep2, _ = gru(hold_fill(x2, mask), mask, gap_age(mask))
    assert torch.allclose(rep2[:, :40], rep[:, :40])                # future input cannot change the past


def test_backbones_finite_backward_and_shapes():
    for arch in ("lstm", "transformer"):
        m = PoseNet(arch)
        out = m(torch.randn(3, C.WIN, 72))
        assert out["leaf"].shape == (3, C.WIN, 15) and out["full"].shape == (3, C.WIN, 63)
        assert out["red6"].shape == (3, C.WIN, 90)
        sum(v.pow(2).mean() for v in out.values()).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_lookahead_bound_pose_and_trajectory():
    """Perturbing frames beyond t+5 leaves pose and trajectory at <= t unchanged."""
    torch.manual_seed(1)
    T, t = 80, 40
    R = r6d_to_matrix(torch.randn(T, 6, 6))
    x = torch.cat([torch.randn(T, 18) * 0.1, R.reshape(T, 54)], -1)
    x2 = x.clone()
    x2[t + C.FUTURE + 1:] = x2[t + C.FUTURE + 1:] + torch.randn_like(x2[t + C.FUTURE + 1:])
    for arch in ("lstm", "transformer"):
        pose, heads = PoseNet(arch).eval(), TranslationHeads().eval()
        outs = []
        for xx in (x, x2):
            o = O.run_sequence(pose, heads, xx)
            Rr = xx[:, C.ori_slice(5)].reshape(-1, 3, 3)
            loc = reduced_to_local(Rr, o["red6"])
            _, pos = fk(loc, torch.from_numpy(BONES))
            f = pos[:, C.FEET].numpy()
            v, _ = O.fused_velocity(o["contact"].numpy(), o["vel"].numpy(), Rr.numpy(), f,
                                    np.concatenate([f[:1], f[:-1]]))
            j = np.zeros((T, 22, 3))
            j[:, [7, 8, 10, 11]] = pos[:, [7, 8, 10, 11]].numpy()
            outs.append((o, O.integrate(v, j, np.zeros(3), -10.0)))
        (o1, p1), (o2, p2) = outs
        for k in o1:
            assert torch.allclose(o1[k][: t + 1], o2[k][: t + 1]), (arch, k)
        assert np.allclose(p1[: t + 1], p2[: t + 1]), arch
        assert not torch.allclose(o1["red6"][t + 1:], o2["red6"][t + 1:])  # the check can fail


def test_reduced_decode_reproduces_gt():
    d = np.load(Path(__file__).resolve().parents[1] / "data/processed/val.npz")
    lrot = torch.from_numpy(d["lrot"][:200])
    red6 = torch.from_numpy(d["red6"][:200])
    root = lrot[:, 0]
    loc = reduced_to_local(root, red6)
    keep = [j for j in range(C.N_JOINTS) if j not in C.IGNORED]
    # non-ignored joints whose parents are reduced/root reproduce the GT local rotations
    assert torch.allclose(loc[:, keep], lrot[:, keep], atol=1e-4)


def test_schedule_replayable_and_valid():
    lens = [3000, 5000, 1200]
    a, b = make_schedule(lens, seed=7), make_schedule(lens, seed=7)
    assert schedule_hash(a) == schedule_hash(b)
    for tr in a:
        assert tr["onset"] >= 60 and tr["onset"] + tr["length"] + RECOVERY + C.FUTURE < lens[tr["seq"]]
        assert 6 <= tr["length"] <= 30 and tr["sensor"] in C.FAULTABLE_SENSORS


def test_dip_adapter_on_synthetic_pickle(tmp_path):
    """Fixture check only: real DIP-IMU clips are registration-gated and unverified here."""
    import pickle
    from src.data.dip_adapter import convert_clip
    T = 40
    acc = np.random.randn(T, 17, 3)
    ori = np.tile(np.eye(3), (T, 17, 1, 1))
    acc[20:23, 7] = np.nan                                         # native gap on the left wrist
    pose = np.zeros((T, 72))
    pose[:, 3 * 18 + 1] = 0.5                                      # left elbow about +Y
    with open(tmp_path / "clip.pkl", "wb") as f:
        pickle.dump({"imu_acc": acc, "imu_ori": ori, "gt": pose}, f)
    c = convert_clip(tmp_path / "clip.pkl", trim=6)
    assert c["imu"].shape == (28, 72) and np.isfinite(c["imu"]).all()
    assert (~c["valid"]).sum() == 3 and not c["valid"][14:17, 0].any()   # mask kept, rows 20-22 -> 14-16
    assert np.allclose(c["acc_w"][14:17, 0], c["acc_w"][13, 0])           # causal (past-only) fill
    assert np.allclose(c["lrot"][:, 18], euler_to_matrix(np.array([[0.0, np.rad2deg(0.5), 0.0]]), "xyz")[0], atol=1e-6)
