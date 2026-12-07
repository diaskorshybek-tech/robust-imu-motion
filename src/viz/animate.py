"""Synchronized reference / prediction skeleton animations (package 16).

python -m src.viz.animate --kind outage    # 500 ms left-forearm outage: reference vs B vs D
python -m src.viz.animate --kind typical   # clean walking: reference vs LSTM vs Transformer
python -m src.viz.animate --kind difficult # clean fall-and-get-up: reference vs LSTM vs Transformer

Wrist, ankle and toe rotations are not estimated (TransPose ignored joints) and are
drawn neutral in every panel, including the reference, so differences are the ones
the metrics measure. Predicted root trajectories start at the reference position at
the clip start and are integrated from the fused velocity (no ground-truth feedback).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .. import contracts as C  # noqa: E402
from ..evaluation import online as O  # noqa: E402
from ..models.kinematics import fk, gt_eval_local, reduced_to_local  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COL = {"ref": "#191919", "A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
OFFLINE = "#dc3c3d"   # status: critical (sensor offline), always shown with a text label
SENSOR_CHAIN = {0: [16, 18, 20], 1: [17, 19, 21], 2: [1, 4, 7], 3: [2, 5, 8]}


def load_test():
    d = np.load("data/processed/test.npz")
    return d


def seq_arrays(d, name):
    names = list(d["names"])
    i = names.index(name)
    s, n = int(d["seq_start"][i]), int(d["seq_len"][i])
    return {k: d[k][s:s + n] for k in ("imu", "lrot", "pos")}


@torch.no_grad()
def predict(system, x_full, f0, f1, bones, p0, floor):
    pose, heads, _ = system
    frames = torch.arange(f0 - 1, f1)
    xp = O.pad_seq(x_full)
    X = xp[frames.view(-1, 1) + torch.arange(C.WIN).view(1, -1)]
    out = O.run_windows(pose, heads, X)
    Rr = x_full[frames][:, C.ori_slice(5)].reshape(-1, 3, 3)
    loc = reduced_to_local(Rr, out["red6"])
    _, pos = fk(loc, bones)
    pos = pos.numpy()
    feet = pos[:, C.FEET]
    v, prob = O.fused_velocity(out["contact"].numpy()[1:], out["vel"].numpy()[1:], Rr.numpy()[1:],
                               feet[1:], feet[:-1])
    v[0] = 0
    j = pos[1:]
    traj = O.integrate(v, j, p0, floor)
    return j + traj[:, None], prob


def reference(seq, f0, f1, bones):
    loc = gt_eval_local(torch.from_numpy(seq["lrot"][f0:f1]))
    _, pos = fk(loc, bones)
    return pos.numpy() + seq["pos"][f0:f1, :1]


def draw_skeleton(ax, J, i, col, floor, hl=(), r=1.0, trail=True, center=None, zoom=1.35):
    c = J[i, 0] if center is None else center
    gx = np.linspace(np.floor(c[0] - r), np.ceil(c[0] + r), 5)
    gz = np.linspace(np.floor(c[2] - r), np.ceil(c[2] + r), 5)
    for g in gx:
        ax.plot([g, g], [gz[0], gz[-1]], [floor, floor], color=GRID, lw=0.8)
    for g in gz:
        ax.plot([gx[0], gx[-1]], [g, g], [floor, floor], color=GRID, lw=0.8)
    if trail:
        tr = J[max(0, i - 120):i + 1, 0]
        ax.plot(tr[:, 0], tr[:, 2], np.full(len(tr), floor), color=col, lw=1.2, alpha=0.5)
    for j, p in enumerate(C.PARENTS):
        if p < 0:
            continue
        cc = OFFLINE if (j in hl and p in hl) else col
        ax.plot([J[i, p, 0], J[i, j, 0]], [J[i, p, 2], J[i, j, 2]], [J[i, p, 1], J[i, j, 1]],
                color=cc, lw=3.0 if cc == OFFLINE else 2.4, solid_capstyle="round")
    ax.scatter(J[i, :, 0], J[i, :, 2], J[i, :, 1], color=col, s=6)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[2] - r, c[2] + r)
    ax.set_zlim(floor - 0.05, floor + 1.95)
    ax.set_box_aspect((2 * r, 2 * r, 2.0), zoom=zoom)
    ax.view_init(elev=8, azim=-70)
    ax.set_axis_off()


def filmstrip(panels, times, path, gap=None, floor=0.0, title=""):
    """Rows = panels, columns = selected clip frames; the reference root centres each column."""
    fig = plt.figure(figsize=(2.3 * len(times), 2.9 * len(panels)), dpi=150)
    for r, (lab, col, J) in enumerate(panels):
        for k, i in enumerate(times):
            ax = fig.add_subplot(len(panels), len(times), r * len(times) + k + 1, projection="3d")
            hl = SENSOR_CHAIN[gap[2]] if gap and gap[0] <= i < gap[1] else ()
            draw_skeleton(ax, J, i, col, floor, hl=hl, r=0.85, trail=False, center=J[i, 0], zoom=1.1)
            if r == 0:
                state = "  (IMU offline)" if gap and gap[0] <= i < gap[1] else ""
                ax.set_title(f"t = {(i - (gap[0] if gap else 0)) / C.FPS * 1000:+.0f} ms{state}" if gap
                             else f"t = {i / C.FPS:.1f} s", fontsize=9,
                             color=OFFLINE if state else INK2, pad=0)
        fig.text(0.005, 1 - (r + 0.5) / len(panels), lab, rotation=90, va="center", ha="left", fontsize=10,
                 fontweight="bold", color=INK)
    if title:
        fig.suptitle(title, fontsize=11, color=INK)
    fig.subplots_adjust(left=0.03, right=1, top=0.92 if title else 0.97, bottom=0, wspace=0, hspace=0.02)
    fig.savefig(path)
    plt.close(fig)


def render(panels, path, fps_out=30, step=2, title="", gap=None, floor=0.0, subtitle=""):
    """panels: list of (label, color, joints (N,22,3)). gap: (start, end, sensor) in clip frames."""
    N = len(panels[0][2])
    frames = range(0, N, step)
    writer = imageio.get_writer(path, fps=fps_out, codec="libx264", quality=None,
                                ffmpeg_params=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"],
                                macro_block_size=8)
    fig = plt.figure(figsize=(4.0 * len(panels), 4.9), dpi=100)
    axes = [fig.add_subplot(1, len(panels), k + 1, projection="3d") for k in range(len(panels))]
    for i in frames:
        for ax, (lab, col, J) in zip(axes, panels):
            ax.cla()
            hl = SENSOR_CHAIN[gap[2]] if gap and gap[0] <= i < gap[1] else ()
            draw_skeleton(ax, J, i, col, floor, hl=hl)
            ax.set_title(lab, color=INK, fontsize=11, fontweight="bold", pad=0)
        fig.suptitle(title, color=INK, fontsize=12, y=0.99)
        status = f"t = {i / C.FPS:5.2f} s"
        if gap:
            nm = C.SENSOR_NAMES[gap[2]].replace("l_", "left ").replace("r_", "right ").upper()
            status += "    " + (f"● {nm} IMU OFFLINE" if gap[0] <= i < gap[1] else "sensor online")
        fig.texts.clear()
        fig.text(0.5, 0.035, status, ha="center", color=OFFLINE if gap and gap[0] <= i < gap[1] else INK2,
                 fontsize=11, fontweight="bold" if gap and gap[0] <= i < gap[1] else "normal")
        if subtitle:
            fig.text(0.5, 0.005, subtitle, ha="center", color=INK2, fontsize=8.5)
        fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.07, wspace=0)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(img)
    writer.close()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["outage", "typical", "difficult"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/animations")
    ap.add_argument("--seq", default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--trial", type=int, default=None, help="outage: replay this trial of the held-out manifest")
    args = ap.parse_args()
    torch.set_num_threads(2)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    d = load_test()
    bones = torch.from_numpy(d["bones"])
    defaults = {"outage": ("walk3_subject5", 40.0), "typical": ("walk1_subject5", 30.0),
                "difficult": ("fallAndGetUp1_subject5", 20.0)}
    name, start = defaults[args.kind]
    name, start = args.seq or name, args.start if args.start is not None else start
    seq = seq_arrays(d, name)
    f0 = int(start * C.FPS)
    f1 = f0 + int(args.seconds * C.FPS)
    x = torch.from_numpy(seq["imu"])
    p0 = seq["pos"][f0, 0]
    floor = float(seq["pos"][0, [7, 8, 10, 11], 1].min())
    ref = reference(seq, f0, f1, bones)
    pr = f"runs/pose"
    if args.kind == "outage" and args.trial is None:
        # default: the 500 ms trial whose paired D-B affected-limb difference is the median one (seed 0),
        # so the example is representative rather than hand-picked
        fb, fd = Path(f"runs/evaluation/trials_B_s{args.seed}.csv"), Path(f"runs/evaluation/trials_D_s{args.seed}.csv")
        if fb.exists() and fd.exists():
            import pandas as pd
            tb = pd.read_csv(fb).sort_values("trial").set_index("trial")
            td = pd.read_csv(fd).sort_values("trial").set_index("trial")
            sel = (td.length == 30) & td.sensor.isin(["l_forearm", "r_forearm"])   # arm outages are easy to see
            diff = (td.gap_limb - tb.gap_limb)[sel]
            args.trial = int((diff - diff.median()).abs().idxmin())
            print(f"median 500 ms forearm trial: {args.trial} of {len(diff)}  D-B affected-limb diff "
                  f"{diff.loc[args.trial]:+.2f} cm (median {diff.median():+.2f})")
    if args.kind == "outage" and args.trial is not None:
        import json
        tr = json.loads(Path("data/manifests/faults/test_faults.json").read_text())["trials"][args.trial]
        name = str(d["names"][tr["seq"]])
        seq = seq_arrays(d, name)
        x = torch.from_numpy(seq["imu"])
        f0 = max(1, tr["onset"] - int(1.5 * C.FPS))
        f1 = min(len(x) - C.FUTURE - 1, f0 + int(args.seconds * C.FPS))
        p0 = seq["pos"][f0, 0]
        floor = float(seq["pos"][0, [7, 8, 10, 11], 1].min())
        ref = reference(seq, f0, f1, bones)
    if args.kind == "outage":
        if args.trial is not None:
            onset, L, sensor = tr["onset"], tr["length"], tr["sensor"]
        else:
            onset, L, sensor = f0 + 2 * C.FPS, 30, 0
        B = O.load_system(f"{pr}/transformer_s{args.seed}", "transformer")
        D = O.load_system(f"{pr}/transformer_s{args.seed}", "transformer", f"runs/repair/s{args.seed}/D.pt")
        xB = x.clone()
        xB[onset:onset + L] = O.hold_fill_gap(x, sensor, onset, L)
        xD = x.clone()
        xD[onset:onset + L] = O.gru_fill(D[2], x, sensor, onset, L)
        JB, _ = predict(B, xB, f0, f1, bones, p0, floor)
        JD, _ = predict(D, xD, f0, f1, bones, p0, floor)
        # outage: show 2 s before, the 500 ms gap, and recovery
        panels = [("Reference (mocap)", COL["ref"], ref), ("B: Transformer + causal fill", COL["B"], JB),
                  ("D: Transformer + task-aware GRU", COL["D"], JD)]
        g = (onset - f0, onset - f0 + L, sensor)
        filmstrip(panels, [g[0] - 6, g[0] + 10, g[0] + 20, g[0] + 29, g[1] + 15], f"{args.out}/outage_filmstrip.png",
                  gap=g, floor=floor)
        limb = C.SENSOR_NAMES[sensor].replace("_", " ").replace("l ", "left ").replace("r ", "right ")
        render(panels, f"{args.out}/outage_{name}_{C.SENSOR_NAMES[sensor]}_{int(L / C.FPS * 1000)}ms.mp4", gap=g,
               floor=floor, title=f"{int(L / C.FPS * 1000)} ms {limb} IMU outage · held-out subject 5 · {name}",
               subtitle="Wrist/ankle/toe rotations are not estimated and are drawn neutral in all panels.")
    else:
        A = O.load_system(f"{pr}/lstm_s{args.seed}", "lstm")
        B = O.load_system(f"{pr}/transformer_s{args.seed}", "transformer")
        JA, _ = predict(A, x, f0, f1, bones, p0, floor)
        JB, _ = predict(B, x, f0, f1, bones, p0, floor)
        panels = [("Reference (mocap)", COL["ref"], ref), ("LSTM backbone", COL["A"], JA),
                  ("Transformer backbone", COL["B"], JB)]
        label = "typical clip" if args.kind == "typical" else "difficult clip"
        n = f1 - f0
        filmstrip(panels, [int(n * q) for q in (0.1, 0.3, 0.5, 0.7, 0.9)], f"{args.out}/{args.kind}_filmstrip.png",
                  floor=floor)
        render(panels, f"{args.out}/{args.kind}_{name}.mp4", floor=floor,
               title=f"Clean six-IMU input, {label} · held-out subject 5 · {name}",
               subtitle="Root trajectory integrated online from contact/velocity fusion; neutral wrists/ankles/toes.")
    print("saved", args.kind, name)


if __name__ == "__main__":
    main()
