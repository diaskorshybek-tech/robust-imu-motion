"""Held-out evaluation of variants A-E (packages 11 and 15).

  A LSTM + causal fill      B Transformer + causal fill
  C LSTM + task-aware GRU   D Transformer + task-aware GRU   E Transformer + sensor-only GRU

One fault schedule (seeded, hashed, saved) is replayed for every variant and seed.
Clean outputs depend only on the backbone (repair copies observed readings), so the
clean pass runs once per backbone and seed.

python -m src.evaluation.evaluate --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import contracts as C
from ..faults.schedule import RECOVERY, load_or_make_schedule
from ..geometry import geodesic_deg
from . import online as O

VARIANTS = {"A": ("lstm", None), "B": ("transformer", None), "C": ("lstm", "C"),
            "D": ("transformer", "D"), "E": ("transformer", "E")}
HORIZONS = {"1s": 60, "2s": 120, "5s": 300, "10s": 600}
LIMB_JOINTS = {0: [18, 20], 1: [19, 21], 2: [4, 7, 10], 3: [5, 8, 11]}   # elbow+wrist / knee+ankle+foot


def load_test(path="data/processed/test.npz"):
    d = np.load(path)
    t = {k: torch.from_numpy(np.ascontiguousarray(d[k])) for k in ("imu", "lrot", "pos", "contact")}
    t.update(seq_start=d["seq_start"], seq_len=d["seq_len"], names=d["names"], bones=torch.from_numpy(d["bones"]))
    # datasets without global translation (DIP-IMU) report trajectory/contact metrics as unavailable
    t["has_traj"] = bool(d["pos_root_valid"].any()) if "pos_root_valid" in d.files else True
    return t


def seq_slice(test, i):
    s, n = int(test["seq_start"][i]), int(test["seq_len"][i])
    return slice(s, s + n)


def root_R_of(x):
    return x[:, C.ori_slice(5)].reshape(-1, 3, 3)


# ------------------------------------------------------------------------- clean pass


def clean_pass(pose, heads, test, keep_red6=False, n_seqs=None):
    per = {k: [] for k in ("mpjpe", "ang", "sip", "contact", "vel", "joints4", "v", "traj", "red6", "pj")}
    summary = {"jitter_pred": [], "jitter_gt": [], "slide_pred": [], "slide_gt": []}
    drift = {h: [] for h in HORIZONS}
    drift_xz = {h: [] for h in HORIZONS}
    dist = {h: [] for h in HORIZONS}
    f1_tp = f1_fp = f1_fn = 0
    for i in range(n_seqs or len(test["seq_len"])):
        sl = seq_slice(test, i)
        x = test["imu"][sl]
        out = O.run_sequence(pose, heads, x)
        sc = O.decode_and_score(out["red6"], root_R_of(x), test["lrot"][sl], test["bones"])
        pos = sc["pos"].numpy()
        j4 = pos[:, [7, 8, 10, 11]]
        prev = np.concatenate([j4[:1], j4[:-1]])
        v, prob = O.fused_velocity(out["contact"].numpy(), out["vel"].numpy(), root_R_of(x).numpy(),
                                   j4[:, :2], prev[:, :2])
        gt = test["pos"][sl].numpy()
        floor = gt[0, [7, 8, 10, 11], 1].min()                 # floor calibrated at the first frame
        traj = O.integrate(v, _lowest_pad(j4), gt[0, 0], floor)
        for k, val in (("mpjpe", sc["mpjpe"]), ("ang", sc["ang"]), ("sip", sc["sip"])):
            per[k].append(val.numpy())
        per["pj"].append(sc["pj"].numpy().astype(np.float32))
        per["contact"].append(out["contact"].numpy())
        per["vel"].append(out["vel"].numpy())
        per["joints4"].append(j4)
        per["v"].append(v)
        per["traj"].append(traj)
        if keep_red6:
            per["red6"].append(out["red6"].numpy().astype(np.float16))
        # jitter (root-relative joint positions), units of 100 m/s^3
        jerk = lambda p: np.linalg.norm(p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3], axis=-1).mean() * C.FPS ** 3 / 100
        summary["jitter_pred"].append(jerk(pos))
        summary["jitter_gt"].append(jerk(sc["pos_gt"].numpy()))
        # trajectory drift at horizons (initial alignment at every segment start)
        for h, H in HORIZONS.items():
            st = np.arange(0, len(gt) - H, 30)
            dp = traj[st + H] - traj[st]
            dg = gt[st + H, 0] - gt[st, 0]
            drift[h].append(np.linalg.norm(dp - dg, axis=-1))
            drift_xz[h].append(np.linalg.norm((dp - dg)[:, [0, 2]], axis=-1))
            cum = np.concatenate([[0], np.linalg.norm(np.diff(gt[:, 0], axis=0)[:, [0, 2]], axis=-1).cumsum()])
            dist[h].append(cum[st + H] - cum[st])
        # foot sliding during (pseudo-label) contact, cm/s
        lab = test["contact"][sl].numpy() > 0.5
        both = lab[1:] & lab[:-1]
        fw = traj[:, None] + j4[:, :2]
        fg = gt[:, C.FEET]
        sp = np.linalg.norm(np.diff(fw, axis=0)[..., [0, 2]], axis=-1) * C.FPS * 100
        sg = np.linalg.norm(np.diff(fg, axis=0)[..., [0, 2]], axis=-1) * C.FPS * 100
        summary["slide_pred"].append(sp[both])
        summary["slide_gt"].append(sg[both])
        pred_c = prob > 0.5
        f1_tp += (pred_c & lab).sum()
        f1_fp += (pred_c & ~lab).sum()
        f1_fn += (~pred_c & lab).sum()
    cat = {k: np.concatenate(v) for k, v in per.items() if v}
    if not test["has_traj"]:
        summary["slide_pred"] = summary["slide_gt"] = [np.array([np.nan])]
        drift = drift_xz = dist = {h: [np.array([np.nan])] for h in HORIZONS}
        f1_tp, f1_fp, f1_fn = np.nan, 0, 0
    res = {"mpjpe_cm": float(cat["mpjpe"].mean()), "ang_deg": float(cat["ang"].mean()),
           "sip_deg": float(cat["sip"].mean()),
           "jitter_pred_100ms3": float(np.mean(summary["jitter_pred"])),
           "jitter_gt_100ms3": float(np.mean(summary["jitter_gt"])),
           "foot_slide_cms": float(np.concatenate(summary["slide_pred"]).mean()),
           "foot_slide_gt_cms": float(np.concatenate(summary["slide_gt"]).mean()),
           "contact_f1": float(2 * f1_tp / (2 * f1_tp + f1_fp + f1_fn))}
    for h in HORIZONS:
        res[f"drift3d_{h}_m"] = float(np.concatenate(drift[h]).mean())
        res[f"driftxz_{h}_m"] = float(np.concatenate(drift_xz[h]).mean())
        res[f"dist_{h}_m"] = float(np.concatenate(dist[h]).mean())
    res["seq_mpjpe_cm"] = {str(test["names"][i]): float(per["mpjpe"][i].mean()) for i in range(len(per["mpjpe"]))}
    return res, cat


def _lowest_pad(j4):
    """integrate() reads joints [7,8,10,11]; place the four stored joints there."""
    out = np.zeros((len(j4), 22, 3))
    out[:, [7, 8, 10, 11]] = j4
    return out


# ------------------------------------------------------------------------ fault trials


@torch.no_grad()
def _score_chunk(ks, meta, out, trials, test, clean, fills, starts, rows, spans):
    off = 0
    for idx, k in enumerate(ks):
        tr = trials[k]
        n = meta[idx]
        o, L, s = tr["onset"], tr["length"], tr["sensor"]
        g0 = int(starts[tr["seq"]])
        t_aff = np.arange(o - 5, o + L + 20)                    # sequence-local frames
        gidx = g0 + t_aff
        x_aff = test["imu"][gidx]
        sc = O.decode_and_score(out["red6"][off:off + n], root_R_of(x_aff), test["lrot"][gidx], test["bones"])
        mp, an, sp = sc["mpjpe"].numpy(), sc["ang"].numpy(), sc["sip"].numpy()
        lj = LIMB_JOINTS[s]
        lb = sc["pj"].numpy()[:, lj].mean(-1)
        # splice into a span [o-6, o+L+30] (local) with clean values outside affected frames
        span = np.arange(o - 6, o + L + RECOVERY + 1)
        gspan = g0 + span
        mp_s, an_s, sp_s = clean["mpjpe"][gspan].copy(), clean["ang"][gspan].copy(), clean["sip"][gspan].copy()
        lb_c = clean["pj"][gspan][:, lj].mean(-1)
        lb_s = lb_c.copy()
        j4 = clean["joints4"][gspan].copy()
        cl = clean["contact"][gspan].copy()
        ve = clean["vel"][gspan].copy()
        ia = t_aff - span[0]
        mp_s[ia], an_s[ia], sp_s[ia] = mp, an, sp
        lb_s[ia] = lb
        j4[ia] = sc["pos"].numpy()[:, [7, 8, 10, 11]]
        cl[ia] = out["contact"][off:off + n].numpy()
        ve[ia] = out["vel"][off:off + n].numpy()
        Rr = root_R_of(test["imu"][gspan]).numpy()
        v_f, _ = O.fused_velocity(cl[1:], ve[1:], Rr[1:], j4[1:, :2], j4[:-1, :2])
        v_c = clean["v"][gspan[1:]]
        gt = test["pos"][gspan, 0].numpy()
        d_gt = (gt[-1] - gt[0])[[0, 2]]
        gap = slice(6, 6 + L)
        rec = slice(6 + L, 6 + L + RECOVERY)
        # sensor reconstruction error on the gap frames
        filled, clean_x = fills[k], test["imu"][g0 + o:g0 + o + L]
        Ro, Rc = filled[:, C.ori_slice(s)].reshape(-1, 3, 3), clean_x[:, C.ori_slice(s)].reshape(-1, 3, 3)
        acc_err = ((filled[:, C.acc_slice(s)] - clean_x[:, C.acc_slice(s)]).norm(dim=-1) * C.ACC_SCALE).mean()
        if not test["has_traj"]:
            v_f = v_c = np.full((1, 3), np.nan)
        rows.append({"trial": k, "seq": tr["seq"], "sensor": C.SENSOR_NAMES[s], "length": L, "onset": o,
                     "gap_mpjpe": mp_s[gap].mean(), "gap_ang": an_s[gap].mean(), "gap_sip": sp_s[gap].mean(),
                     "rec_mpjpe": mp_s[rec].mean(), "rec_ang": an_s[rec].mean(), "rec_sip": sp_s[rec].mean(),
                     "gap_limb": lb_s[gap].mean(), "rec_limb": lb_s[rec].mean(),
                     "clean_gap_limb": lb_c[gap].mean(), "clean_rec_limb": lb_c[rec].mean(),
                     "clean_gap_mpjpe": clean["mpjpe"][gspan][gap].mean(),
                     "clean_rec_mpjpe": clean["mpjpe"][gspan][rec].mean(),
                     "clean_gap_ang": clean["ang"][gspan][gap].mean(),
                     "disp_err_fault_cm": np.linalg.norm(v_f.sum(0)[[0, 2]] - d_gt) * 100,
                     "disp_err_clean_cm": np.linalg.norm(v_c.sum(0)[[0, 2]] - d_gt) * 100,
                     "sensor_ori_err_deg": float(geodesic_deg(Ro, Rc).mean()), "sensor_acc_err_ms2": float(acc_err)})
        spans.setdefault(L, []).append(np.stack([mp_s, clean["mpjpe"][gspan], an_s, lb_s, lb_c]))
        off += n


@torch.no_grad()
def fault_trials(pose, heads, gru, test, trials, clean):
    """Recompute only windows that contain the injected gap; splice with clean outputs."""
    starts = test["seq_start"]
    rows, spans = [], {}
    fills = {}
    # ---- fill gaps (hold or GRU, GRU batched by gap length)
    if gru is None:
        for k, tr in enumerate(trials):
            x = test["imu"][seq_slice(test, tr["seq"])]
            fills[k] = O.hold_fill_gap(x, tr["sensor"], tr["onset"], tr["length"])
    else:
        by_len = {}
        for k, tr in enumerate(trials):
            by_len.setdefault(tr["length"], []).append(k)
        for L, ks in by_len.items():
            segs, masks = [], []
            for k in ks:
                tr = trials[k]
                x = test["imu"][seq_slice(test, tr["seq"])]
                o = tr["onset"]
                segs.append(x[o - O.GRU_WARMUP:o + L])
                m = torch.ones(O.GRU_WARMUP + L, C.N_SENSORS, dtype=torch.bool)
                m[O.GRU_WARMUP:, tr["sensor"]] = False
                masks.append(m)
            for b in range(0, len(ks), 512):
                rep = O.gru_fill_batch(gru, torch.stack(segs[b:b + 512]), torch.stack(masks[b:b + 512]))
                for j, k in enumerate(ks[b:b + 512]):
                    fills[k] = rep[j, O.GRU_WARMUP:]
    # ---- process trials in chunks (bounded memory): windows for current frames [o-5, o+L+19]
    CH = 200
    for c0 in range(0, len(trials), CH):
        ks = list(range(c0, min(len(trials), c0 + CH)))
        all_windows, meta = [], []
        for k in ks:
            tr = trials[k]
            x = test["imu"][seq_slice(test, tr["seq"])]
            o, L = tr["onset"], tr["length"]
            seg = x[o - 25:o + L + 25].clone()
            seg[25:25 + L] = fills[k]
            all_windows.append(seg.unfold(0, C.WIN, 1).permute(0, 2, 1))
            meta.append(len(all_windows[-1]))
        out = O.run_windows(pose, heads, torch.cat(all_windows))
        del all_windows
        _score_chunk(ks, meta, out, trials, test, clean, fills, starts, rows, spans)
    return pd.DataFrame(rows), {f"L{L}": np.stack(v) for L, v in spans.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", default="A,B,C,D,E")
    ap.add_argument("--pose_root", default="runs/pose")
    ap.add_argument("--repair_root", default="runs/repair")
    ap.add_argument("--out", default="runs/evaluation")
    ap.add_argument("--schedule", default="data/manifests/faults/test_faults.json")
    ap.add_argument("--test", default="data/processed/test.npz")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max_trials", type=int, default=0)
    ap.add_argument("--max_seqs", type=int, default=0, help="smoke tests: first N test sequences only")
    ap.add_argument("--reuse_clean", action="store_true", help="load a saved clean pass for this backbone/seed")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = load_test(args.test)
    sched = load_or_make_schedule(args.schedule, [int(n) for n in test["seq_len"]],
                                  [str(n) for n in test["names"]])
    trials = [t for t in sched["trials"] if not args.max_seqs or t["seq"] < args.max_seqs]
    trials = trials[: args.max_trials or None]
    print(f"fault schedule {sched['sha256'][:12]}  trials {len(trials)}", flush=True)
    variants = args.variants.split(",")
    for seed in args.seeds:
        for arch in ("lstm", "transformer"):
            vs = [v for v in variants if VARIANTS[v][0] == arch]
            if not vs:
                continue
            pdir = f"{args.pose_root}/{arch}_s{seed}"
            pose, heads, _ = O.load_system(pdir, arch)
            t0 = time.time()
            cache = out / f"clean_{arch}_s{seed}.npz"
            if args.reuse_clean and cache.exists():
                clean = dict(np.load(cache))
                res = json.loads((out / f"clean_{arch}_s{seed}.json").read_text())
            else:
                res, clean = clean_pass(pose, heads, test, keep_red6=(seed == 0), n_seqs=args.max_seqs or None)
                res.update(arch=arch, seed=seed, clean_eval_s=round(time.time() - t0, 1),
                           checkpoint=pdir, schedule_sha256=sched["sha256"])
                (out / f"clean_{arch}_s{seed}.json").write_text(json.dumps(res, indent=1))
                np.savez_compressed(cache, **{k: v for k, v in clean.items()})
            print(f"[s{seed} {arch}] clean MPJPE {res['mpjpe_cm']:.2f} cm  ang {res['ang_deg']:.2f}  "
                  f"SIP {res['sip_deg']:.2f}  drift10s {res['driftxz_10s_m']:.3f} m ({time.time() - t0:.0f}s)", flush=True)
            for v in vs:
                gru = None
                if VARIANTS[v][1]:
                    _, _, gru = O.load_system(pdir, arch, f"{args.repair_root}/s{seed}/{VARIANTS[v][1]}.pt")
                t0 = time.time()
                df, spans = fault_trials(pose, heads, gru, test, trials, clean)
                df["variant"], df["seed"] = v, seed
                df.to_csv(out / f"trials_{v}_s{seed}.csv", index=False)
                np.savez_compressed(out / f"spans_{v}_s{seed}.npz", **spans)   # [mpjpe, clean mpjpe, ang, limb, clean limb] over [o-6, o+L+30]
                print(f"   {v}: gap MPJPE {df.gap_mpjpe.mean():.2f}  limb {df.gap_limb.mean():.2f}  rec {df.rec_mpjpe.mean():.2f}  "
                      f"sensor ori {df.sensor_ori_err_deg.mean():.1f} deg  disp {df.disp_err_fault_cm.mean():.1f} cm "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
