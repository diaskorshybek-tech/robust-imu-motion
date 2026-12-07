"""Aggregate held-out results across seeds into tables, paired contrasts and figures
(package 16). Every number in reports/ is computed here from runs/ outputs.

python -m src.evaluation.report --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import contracts as C  # noqa: E402

# validated categorical slots 1-5 (light surface), fixed order A..E
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
LS = {"A": "--", "B": "-", "C": "--", "D": "-", "E": "-"}
MK = {"A": "s", "B": "o", "C": "s", "D": "o", "E": "o"}
NAMES = {"A": "A  LSTM + causal fill", "B": "B  Transformer + causal fill", "C": "C  LSTM + task-aware GRU",
         "D": "D  Transformer + task-aware GRU", "E": "E  Transformer + sensor-only GRU"}
ARCH_OF = {"A": "lstm", "B": "transformer", "C": "lstm", "D": "transformer", "E": "transformer"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CONTRASTS = [("D", "B", "repair benefit (Transformer)"), ("C", "A", "repair benefit (LSTM)"),
             ("D", "C", "architecture, task-aware repair"), ("B", "A", "architecture, causal fill"),
             ("D", "E", "value of pose supervision")]
LIMB_LABEL = {"l_forearm": "Left forearm", "r_forearm": "Right forearm", "l_shank": "Left shank",
              "r_shank": "Right shank"}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2.0,
        "lines.markersize": 6.5, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def ms(mean, std, nd=2):
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def cluster_bootstrap(diff, groups, n=4000, seed=0):
    """95% CI of the mean paired difference, resampling test sequences (clusters)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in ug])
    cnts = np.array([(groups == g).sum() for g in ug])
    idx = rng.integers(0, len(ug), (n, len(ug)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return np.percentile(boots, [2.5, 97.5])


def load(eval_dir, seeds, variants="ABCDE"):
    ev = Path(eval_dir)
    clean = {(a, s): json.loads((ev / f"clean_{a}_s{s}.json").read_text())
             for a in ("lstm", "transformer") for s in seeds if (ev / f"clean_{a}_s{s}.json").exists()}
    trials = pd.concat([pd.read_csv(ev / f"trials_{v}_s{s}.csv") for v in variants for s in seeds
                        if (ev / f"trials_{v}_s{s}.csv").exists()], ignore_index=True)
    return clean, trials


def tables(clean, trials, seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    # ---------- clean (depends on backbone only)
    rows = []
    keys = [("mpjpe_cm", "MPJPE (cm)"), ("ang_deg", "Angular err (deg)"), ("sip_deg", "SIP err (deg)"),
            ("jitter_pred_100ms3", "Jitter (100 m/s³)"), ("foot_slide_cms", "Foot sliding (cm/s)"),
            ("contact_f1", "Contact F1"), ("driftxz_1s_m", "Root drift 1 s (m)"),
            ("driftxz_5s_m", "Root drift 5 s (m)"), ("driftxz_10s_m", "Root drift 10 s (m)")]
    for a, nm in (("lstm", "LSTM (A, C)"), ("transformer", "Transformer (B, D, E)")):
        r = {"Backbone": nm, "seeds": len([s for s in seeds if (a, s) in clean])}
        for k, lab in keys:
            vals = np.array([clean[(a, s)][k] for s in seeds if (a, s) in clean])
            r[lab] = ms(vals.mean(), vals.std(), 3 if "drift" in k or "f1" in k else 2)
            r["_" + k] = vals.mean()
        rows.append(r)
    ref = clean[next(iter(clean))]
    rows.append({"Backbone": "Reference motion", "Jitter (100 m/s³)": f"{ref['jitter_gt_100ms3']:.2f}",
                 "Foot sliding (cm/s)": f"{ref['foot_slide_gt_cms']:.2f}"})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(out / "clean_summary.csv", index=False)
    # ---------- fault trials per variant (mean over trials, then mean ± std over seeds)
    m = trials.groupby(["variant", "seed"]).mean(numeric_only=True)
    cols = [("gap_limb", "Affected limb, gap (cm)"), ("clean_gap_limb", "Affected limb, same frames clean (cm)"),
            ("rec_limb", "Affected limb, recovery 0.5 s (cm)"),
            ("gap_mpjpe", "Gap MPJPE (cm)"), ("clean_gap_mpjpe", "Gap MPJPE, same frames clean (cm)"),
            ("gap_ang", "Gap angular (deg)"), ("gap_sip", "Gap SIP (deg)"),
            ("rec_mpjpe", "Recovery 0.5 s MPJPE (cm)"),
            ("sensor_ori_err_deg", "Repaired IMU orientation err (deg)"),
            ("sensor_acc_err_ms2", "Repaired IMU acc err (m/s²)"),
            ("disp_err_fault_cm", "Root displacement err, faulted (cm)"),
            ("disp_err_clean_cm", "Root displacement err, clean (cm)")]
    frows = []
    for v in "ABCDE":
        if v not in m.index.get_level_values(0):
            continue
        r = {"Variant": NAMES[v]}
        for k, lab in cols:
            vals = m.loc[v][k].values
            r[lab] = ms(vals.mean(), vals.std())
            r["_" + k] = vals.mean()
        frows.append(r)
    fdf = pd.DataFrame(frows)
    fdf.to_csv(out / "fault_summary.csv", index=False)
    # ---------- paired contrasts
    crow = []
    for a, b, what in CONTRASTS:
        for metric in ("gap_limb", "gap_mpjpe", "rec_limb", "gap_ang", "disp_err_fault_cm"):
            per_seed, cis, wins = [], [], []
            for s in seeds:
                ta = trials[(trials.variant == a) & (trials.seed == s)].sort_values("trial")
                tb = trials[(trials.variant == b) & (trials.seed == s)].sort_values("trial")
                if len(ta) == 0 or len(tb) == 0:
                    continue
                d = ta[metric].values - tb[metric].values
                per_seed.append(d.mean())
                cis.append(cluster_bootstrap(d, ta["seq"].values, seed=s))
                wins.append((d < 0).mean())
            if not per_seed:
                continue
            per_seed = np.array(per_seed)
            crow.append({"Contrast": f"{a} − {b}", "Isolates": what, "Metric": metric,
                         "Mean diff (seeds)": per_seed.mean(), "SD over seeds": per_seed.std(),
                         "Seeds favouring " + a: f"{(per_seed < 0).sum()}/{len(per_seed)}",
                         "Per-seed diffs": "; ".join(f"{d:+.2f}" for d in per_seed),
                         "Per-seed 95% CI (cluster bootstrap)": "; ".join(f"[{c[0]:+.2f}, {c[1]:+.2f}]" for c in cis),
                         "Trials where " + a + " better": f"{np.mean(wins) * 100:.0f}%"})
    ctr = pd.DataFrame(crow)
    ctr.to_csv(out / "contrasts.csv", index=False)
    # ---------- by limb and by duration (seed-averaged)
    agg = lambda col, by: trials.groupby(["variant", by, "seed"])[col].mean().groupby(["variant", by]).mean().unstack()
    lim = agg("gap_limb", "sensor")
    dur = agg("gap_limb", "length")
    rec = agg("gap_mpjpe", "length")
    lim.to_csv(out / "gap_limb_by_limb.csv")
    dur.to_csv(out / "gap_limb_by_duration.csv")
    rec.to_csv(out / "gap_mpjpe_by_duration.csv")
    agg("clean_gap_limb", "length").to_csv(out / "clean_limb_by_duration.csv")
    agg("clean_gap_limb", "sensor").to_csv(out / "clean_limb_by_limb.csv")
    counts = {"trials_per_variant_seed": int(len(trials) / max(1, trials.groupby(["variant", "seed"]).ngroups)),
              "test_sequences": int(trials.seq.nunique()), "seeds": list(map(int, seeds))}
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    return cdf, fdf, ctr, lim, dur, rec


_PENDING = {}


def _label_end(ax, x, y, text, color):
    """Queue a direct end-of-line label; _flush_labels places them without overlaps."""
    _PENDING.setdefault(id(ax), (ax, []))[1].append([float(y), float(x), text])


def _flush_labels():
    for ax, items in _PENDING.values():
        lo, hi = ax.get_ylim()
        gap = 0.045 * (hi - lo)
        items.sort()
        for k in range(1, len(items)):
            items[k][0] = max(items[k][0], items[k - 1][0] + gap)
        for y, x, text in items:
            ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10,
                        color=INK, fontweight="bold", annotation_clip=False)
    _PENDING.clear()


def fig_training(pose_root, out, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for arch, v, lab in (("lstm", "A", "LSTM"), ("transformer", "B", "Transformer")):
        for s in seeds:
            f = Path(pose_root) / f"{arch}_s{s}" / "log.jsonl"
            if not f.exists():
                continue
            recs = [json.loads(l) for l in f.read_text().splitlines()]
            tr = [(r["it"], r["loss"]) for r in recs if r["stage"] == "pose"]
            va = [(r["it"], r["select"]) for r in recs if r["stage"] == "pose_val"]
            it, lo = np.array(tr).T
            k = 5 if len(lo) >= 5 else 1                     # short (smoke-test) logs: no smoothing
            sm = np.convolve(lo, np.ones(k) / k, mode="valid")
            axes[0].plot(it[k - 1:], sm, color=COL[v], ls=LS[v], lw=1.6, alpha=0.9,
                         label=lab if s == seeds[0] else None)
            vi, vl = np.array(va).T
            axes[1].plot(vi, vl, color=COL[v], ls=LS[v], marker=MK[v], lw=1.6, alpha=0.9,
                         label=lab if s == seeds[0] else None)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    axes[0].set(title="Training loss (subjects 1–3, smoothed)", xlabel="iteration", ylabel="pose loss (log scale)")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[1].set(title="Validation loss, unseen subject 4", xlabel="iteration", ylabel="½ clean + ½ gap loss")
    for ax in axes:
        ax.legend(loc="upper right")
    n = len(seeds)
    fig.suptitle(f"Matched training: identical batches, augmentation and budget · {n} seed{'s' if n > 1 else ''} "
                 "per backbone (one line each)", color=INK2, fontsize=10, y=1.02)
    fig.savefig(out / "fig_training_curves.png")
    plt.close(fig)


def fig_duration(dur, rec, clean_limb, clean_ref, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=False)
    x = np.array(dur.columns) / C.FPS * 1000
    panels = ((axes[0], dur, "Affected limb (elbow+wrist / knee+ankle+foot)", "position error (cm)", clean_limb),
              (axes[1], rec, "Whole body (22 joints)", "MPJPE (cm)", clean_ref))
    for ax, tab, title, ylab, ref in panels:
        for v in tab.index:
            ax.plot(x, tab.loc[v].values, color=COL[v], ls=LS[v], marker=MK[v], label=NAMES[v])
            _label_end(ax, x[-1], tab.loc[v].values[-1], v, COL[v])
        for arch, lab in (("lstm", "clean input, LSTM"), ("transformer", "clean input, Transformer")):
            if arch in ref:
                ax.axhline(ref[arch], color=INK2, lw=1, ls=":" if arch == "transformer" else (0, (1, 3)))
                ax.annotate(lab, (x[0], ref[arch]), xytext=(0, 3), textcoords="offset points",
                            fontsize=8.5, color=INK2)
        ax.set(title=title, xlabel="outage length (ms)", ylabel=ylab, xticks=x)
        ax.set_xlim(x[0] - 20, x[-1] + 45)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:len(dur.index)], l[:len(dur.index)], loc="lower center", ncol=3, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.13))
    _flush_labels()
    fig.suptitle("Error during the outage vs outage length (mean over trials, then seeds)", color=INK2,
                 fontsize=10, y=1.02)
    fig.savefig(out / "fig_error_vs_duration.png")
    plt.close(fig)


def fig_timecourse(eval_dir, seeds, out, L=30):
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    t = (np.arange(-6, L + 31)) / C.FPS * 1000
    clean_lines = {}
    for v in "ABCDE":
        arrs = [np.load(Path(eval_dir) / f"spans_{v}_s{s}.npz")[f"L{L}"] for s in seeds
                if (Path(eval_dir) / f"spans_{v}_s{s}.npz").exists()]
        if not arrs:
            continue
        a = np.concatenate(arrs)                  # (n, 3, span)
        ax.plot(t, a[:, 3].mean(0), color=COL[v], ls=LS[v], label=NAMES[v])
        clean_lines[ARCH_OF[v]] = a[:, 4].mean(0)
    for arch, lab in (("lstm", "clean input, LSTM"), ("transformer", "clean input, Transformer")):
        if arch in clean_lines:
            ax.plot(t, clean_lines[arch], color=INK2, lw=1.2, ls=":" if arch == "transformer" else (0, (1, 3)),
                    label=lab)
    ax.axvspan(0, L / C.FPS * 1000, color="#f2f2f2", zorder=0)
    ax.annotate(f"limb IMU missing ({L / C.FPS * 1000:.0f} ms)", (L / C.FPS * 500, ax.get_ylim()[1]),
                ha="center", va="top", fontsize=9, color=INK2)
    ax.axvline(L / C.FPS * 1000 + C.PAST / C.FPS * 1000, color=AXIS, lw=1)
    ax.annotate("window clears gap", (L / C.FPS * 1000 + C.PAST / C.FPS * 1000, ax.get_ylim()[0]),
                xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set(title=f"Error around a {L / C.FPS * 1000:.0f} ms limb outage (mean over trials and seeds)",
           xlabel="time from outage onset (ms)", ylabel="affected-limb position error (cm)")
    ax.set_xlim(t[0], t[-1] + 60)
    ax.legend(loc="center right", fontsize=8.5, bbox_to_anchor=(1.0, 0.62))
    _flush_labels()
    fig.savefig(out / "fig_recovery_timecourse.png")
    plt.close(fig)


def fig_limb(lim, out):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    limbs = [l for l in ("l_forearm", "r_forearm", "l_shank", "r_shank") if l in lim.columns]
    y = np.arange(len(limbs))
    off = np.linspace(-0.28, 0.28, len(lim.index))
    for k, v in enumerate(lim.index):
        ax.plot(lim.loc[v, limbs].values, y + off[k], ls="none", marker=MK[v], color=COL[v], ms=8,
                markeredgecolor="white", markeredgewidth=1.2, label=NAMES[v])
    ax.set_yticks(y, [LIMB_LABEL[l] for l in limbs])
    ax.invert_yaxis()
    ax.set(xlabel="affected-limb position error during outage (cm)", title="Which missing limb hurts most")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    fig.savefig(out / "fig_error_by_limb.png")
    plt.close(fig)


def fig_contrasts(trials, seeds, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    for ax, metric, title in ((axes[0], "gap_limb", "Affected limb, during outage"),
                              (axes[1], "gap_mpjpe", "Whole body, during outage")):
        labels = []
        for i, (a, b, what) in enumerate(CONTRASTS):
            for j, s in enumerate(seeds):
                ta = trials[(trials.variant == a) & (trials.seed == s)].sort_values("trial")
                tb = trials[(trials.variant == b) & (trials.seed == s)].sort_values("trial")
                if len(ta) == 0 or len(tb) == 0:
                    continue
                d = ta[metric].values - tb[metric].values
                lo, hi = cluster_bootstrap(d, ta["seq"].values, seed=s)
                yy = i + (j - (len(seeds) - 1) / 2) * 0.18
                ax.plot([lo, hi], [yy, yy], color=COL[a], lw=2)
                ax.plot(d.mean(), yy, marker=MK[a], color=COL[a], ms=7, markeredgecolor="white")
            labels.append(f"{a} − {b}\n{what}")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(CONTRASTS)), labels, fontsize=9)
        ax.set(title=title, xlabel="paired difference (cm)   ← first variant better")
    axes[0].invert_yaxis()
    fig.suptitle("Paired contrasts on identical faults: one row per seed, 95% CI resampling test sequences",
                 color=INK2, fontsize=10, y=1.02)
    fig.savefig(out / "fig_contrasts.png")
    plt.close(fig)


def fig_trajectory(eval_dir, out, clean, seeds, seq_name="run1_subject5", start_s=8, seconds=8):
    d = np.load("data/processed/test.npz")
    names = list(d["names"])
    if seq_name not in names:
        return
    i = names.index(seq_name)
    s0, n = int(d["seq_start"][i]), int(d["seq_len"][i])
    s = s0 + start_s * C.FPS
    T = min(n - start_s * C.FPS, seconds * C.FPS)
    gt = d["pos"][s:s + T, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.plot(gt[:, 0], gt[:, 2], color=INK, lw=2.4, label="reference (mocap)")
    for arch, v, lab in (("lstm", "A", "LSTM backbone"), ("transformer", "B", "Transformer backbone")):
        f = Path(eval_dir) / f"clean_{arch}_s0.npz"
        if not f.exists():
            continue
        traj = np.load(f)["traj"][s:s + T]
        if len(traj) < T:                                # sequence not evaluated (smoke test subset)
            continue
        traj = traj - traj[0] + gt[0]                    # align at the segment start only
        end_err = np.linalg.norm((traj[-1] - gt[-1])[[0, 2]])
        ax.plot(traj[:, 0], traj[:, 2], color=COL[v], ls=LS[v], lw=2, label=f"{lab} (end error {end_err:.2f} m)")
    path = np.linalg.norm(np.diff(gt[:, [0, 2]], axis=0), axis=-1).sum()
    ax.plot(gt[0, 0], gt[0, 2], marker="o", color=INK, ms=7)
    ax.plot(gt[-1, 0], gt[-1, 2], marker="s", color=INK, ms=6)
    ax.annotate("start", (gt[0, 0], gt[0, 2]), xytext=(8, -4), textcoords="offset points", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set(title=f"{seq_name}: {seconds} s, {path:.0f} m (seed 0)", xlabel="x (m)", ylabel="z (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    # drift vs horizon over every segment of the held-out subject
    ax = axes[1]
    hs = [1, 2, 5, 10]
    for arch, v, lab in (("lstm", "A", "LSTM"), ("transformer", "B", "Transformer")):
        vals = np.array([[clean[(arch, sd)][f"driftxz_{h}s_m"] for h in hs] for sd in seeds if (arch, sd) in clean])
        if len(vals) == 0:
            continue
        m, sdv = vals.mean(0), vals.std(0)
        ax.errorbar(hs, m, yerr=sdv, color=COL[v], ls=LS[v], marker=MK[v], capsize=3,
                    label=f"{lab}: {m[-1]:.2f} m after 10 s")
    dist = [np.mean([clean[k][f"dist_{h}s_m"] for k in clean]) for h in hs]
    ax.set_ylim(bottom=0)
    ax.set_xscale("log")
    ax.set_xticks(hs, [f"{h} s\n({dd:.1f} m)" for h, dd in zip(hs, dist)])
    ax.minorticks_off()
    ax.set(title="Horizontal root drift (all test segments)", xlabel="horizon (mean distance travelled)",
           ylabel="displacement error (m)")
    ax.set_xlim(0.8, 13)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(out / "fig_trajectory.png")
    plt.close(fig)


def fig_per_activity(clean, seeds, out, tab_out):
    rows = []
    for (a, sd), r in clean.items():
        for name, v in r["seq_mpjpe_cm"].items():
            act = re.sub(r"\d*_subject\d", "", name)
            rows.append({"arch": a, "seed": sd, "activity": act, "seq": name, "mpjpe": v})
    df = pd.DataFrame(rows)
    t = df.groupby(["arch", "activity", "seed"]).mpjpe.mean().groupby(["arch", "activity"]).mean().unstack(0)
    t = t.sort_values("transformer")
    t.to_csv(tab_out / "clean_mpjpe_by_activity.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(t))
    for k, (arch, v, lab) in enumerate((("lstm", "A", "LSTM"), ("transformer", "B", "Transformer"))):
        ax.barh(y + (k - 0.5) * 0.38, t[arch].values, height=0.36, color=COL[v], label=lab,
                edgecolor="white", linewidth=1)
        for yy, val in zip(y, t[arch].values):
            ax.annotate(f"{val:.1f}", (val, yy + (k - 0.5) * 0.38), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="MPJPE on clean input (cm)", title="Held-out subject 5 by activity (mean of seeds)")
    ax.legend(loc="upper right")
    fig.savefig(out / "fig_per_activity.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval_dir", default="runs/evaluation")
    ap.add_argument("--pose_root", default="runs/pose")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    style()
    out = Path(args.out)
    tab, figs = out / "tables", out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    clean, trials = load(args.eval_dir, args.seeds)
    cdf, fdf, ctr, lim, dur, rec = tables(clean, trials, args.seeds, tab)
    clean_ref = {a: np.mean([clean[(a, s)]["mpjpe_cm"] for s in args.seeds if (a, s) in clean])
                 for a in ("lstm", "transformer")}
    fig_training(args.pose_root, figs, args.seeds)
    clean_limb = {a: trials[trials.variant.map(ARCH_OF) == a].groupby("seed").clean_gap_limb.mean().mean()
                  for a in ("lstm", "transformer")}
    fig_duration(dur, rec, clean_limb, clean_ref, figs)
    fig_timecourse(args.eval_dir, args.seeds, figs)
    fig_limb(lim, figs)
    fig_contrasts(trials, args.seeds, figs)
    fig_trajectory(args.eval_dir, figs, clean, args.seeds)
    fig_per_activity(clean, args.seeds, figs, tab)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(cdf[[c for c in cdf.columns if not c.startswith("_")]].to_string(index=False))
    print(fdf[[c for c in fdf.columns if not c.startswith("_")]].to_string(index=False))
    print(ctr.to_string(index=False))


if __name__ == "__main__":
    main()
