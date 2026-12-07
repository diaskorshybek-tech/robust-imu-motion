"""What the repair module reconstructs: one 500 ms left-forearm outage on the held-out
subject. Compares the true reading with causal fill (A/B), sensor-only GRU (E) and
task-aware GRU (D).

python -m src.viz.sensor_example --seed 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .. import contracts as C  # noqa: E402
from ..evaluation import online as O  # noqa: E402
from ..evaluation.report import COL, INK, INK2, style  # noqa: E402
from ..geometry import geodesic_deg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq", default="walk3_subject5")
    ap.add_argument("--onset_s", type=float, default=42.0)
    ap.add_argument("--out", default="reports/figures/fig_sensor_repair.png")
    args = ap.parse_args()
    style()
    d = np.load("data/processed/test.npz")
    i = list(d["names"]).index(args.seq)
    s, n = int(d["seq_start"][i]), int(d["seq_len"][i])
    x = torch.from_numpy(d["imu"][s:s + n])
    sensor, L = 0, 30
    o = int(args.onset_s * C.FPS)
    fills = {"A/B causal fill": O.hold_fill_gap(x, sensor, o, L)}
    grus = {}
    for v, lab in (("E", "E sensor-only GRU"), ("D", "D task-aware GRU")):
        _, _, gru = O.load_system(f"runs/pose/transformer_s{args.seed}", "transformer", f"runs/repair/s{args.seed}/{v}.pt")
        grus[lab] = gru
        fills[lab] = O.gru_fill(gru, x, sensor, o, L)
    # aggregate: every 500 ms outage in the held-out manifest (all four limbs)
    import json
    sched = json.loads(Path("data/manifests/faults/test_faults.json").read_text())
    tr = [t for t in sched["trials"] if t["length"] == L]
    segs, masks, truth, holds = [], [], [], []
    imu_all = torch.from_numpy(d["imu"])                     # read once (np.load re-reads per access)
    for t_ in tr:
        st, nn = int(d["seq_start"][t_["seq"]]), int(d["seq_len"][t_["seq"]])
        xx = imu_all[st:st + nn]
        oo, ss = t_["onset"], t_["sensor"]
        segs.append(xx[oo - O.GRU_WARMUP:oo + L])
        m = torch.ones(O.GRU_WARMUP + L, C.N_SENSORS, dtype=torch.bool)
        m[O.GRU_WARMUP:, ss] = False
        masks.append(m)
        truth.append(xx[oo:oo + L, C.ori_slice(ss)].reshape(L, 3, 3))
        holds.append(xx[oo - 1, C.ori_slice(ss)].reshape(1, 3, 3).expand(L, 3, 3))
    truth = torch.stack(truth)
    agg = {"A/B causal fill": geodesic_deg(torch.stack(holds), truth).mean(0).numpy()}
    sens = torch.tensor([t_["sensor"] for t_ in tr])
    for lab, gru in grus.items():
        rep = O.gru_fill_batch(gru, torch.stack(segs), torch.stack(masks))[:, O.GRU_WARMUP:]
        Rr = torch.stack([rep[k, :, C.ori_slice(int(sens[k]))].reshape(L, 3, 3) for k in range(len(tr))])
        agg[lab] = geodesic_deg(Rr, truth).mean(0).numpy()
    span = np.arange(o - 30, o + L + 30)
    t = (span - o) / C.FPS * 1000
    true_R = x[span][:, C.ori_slice(sensor)].reshape(-1, 3, 3)
    elev = lambda R: np.rad2deg(np.arcsin(np.clip(R[:, 1, 0].numpy(), -1, 1)))   # forearm axis (+X) elevation in pelvis frame
    colors = {"A/B causal fill": COL["B"], "E sensor-only GRU": COL["E"], "D task-aware GRU": COL["D"]}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    axes[0].plot(t, elev(true_R), color=INK, lw=2.4, label="true reading")
    for lab, f in fills.items():
        R = true_R.clone()
        R[30:30 + L] = f[:, C.ori_slice(sensor)].reshape(-1, 3, 3)
        axes[0].plot(t[29:31 + L], elev(R)[29:31 + L], color=colors[lab], lw=2, label=lab)
    ends = []
    for lab, err in agg.items():
        axes[1].plot(t[30:30 + L], err, color=colors[lab], lw=2, label=lab)
        ends.append([err[-1], lab.split()[0]])
    ends.sort()
    for k in range(1, len(ends)):                     # keep direct labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 1.2)
    for yv, txt in ends:
        axes[1].annotate(txt, (t[30 + L - 1], yv), xytext=(6, 0), textcoords="offset points", va="center",
                         fontsize=10, fontweight="bold", color=INK)
    for ax in axes:
        ax.axvspan(0, L / C.FPS * 1000, color="#f2f2f2", zorder=0)
    axes[0].set(title="One trial: left-forearm elevation",
                xlabel="time from outage onset (ms)", ylabel="degrees (relative to pelvis)")
    axes[0].legend(fontsize=9, loc="best")
    axes[1].set(title=f"All {len(tr)} outages of 500 ms: filled-reading error",
                xlabel="time from outage onset (ms)", ylabel="mean geodesic error (deg)")
    axes[1].set_xlim(-20, L / C.FPS * 1000 + 70)
    fig.suptitle(f"What the repair module writes into a 500 ms gap · held-out subject 5 · seed {args.seed} · "
                 f"left: {args.seq} at {args.onset_s:.0f} s",
                 color=INK2, fontsize=10, y=1.02)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
