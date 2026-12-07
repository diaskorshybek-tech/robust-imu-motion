"""Collect every number quoted on the slides from runs/ and reports/ (no hand-typed results)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
ev = R / "runs/evaluation"
seeds = [0, 1, 2]
f = {}
# ---- clean (per backbone)
for a, k in (("lstm", "L"), ("transformer", "T")):
    rs = [json.loads((ev / f"clean_{a}_s{s}.json").read_text()) for s in seeds]
    for key, name in (("mpjpe_cm", "mpjpe"), ("ang_deg", "ang"), ("sip_deg", "sip"), ("jitter_pred_100ms3", "jit"),
                      ("foot_slide_cms", "slide"), ("contact_f1", "f1"), ("driftxz_1s_m", "d1"), ("driftxz_2s_m", "d2"),
                      ("driftxz_5s_m", "d5"), ("driftxz_10s_m", "d10"), ("dist_10s_m", "dist10")):
        v = np.array([r[key] for r in rs])
        f[f"{name}_{k}"], f[f"{name}_{k}_sd"] = float(v.mean()), float(v.std())
    f["jit_ref"] = rs[0]["jitter_gt_100ms3"]
    f["slide_ref"] = rs[0]["foot_slide_gt_cms"]
# ---- fault trials
tr = pd.concat([pd.read_csv(ev / f"trials_{v}_s{s}.csv") for v in "ABCDE" for s in seeds])
m = tr.groupby(["variant", "seed"]).mean(numeric_only=True)
for v in "ABCDE":
    for col in ("gap_limb", "clean_gap_limb", "gap_mpjpe", "clean_gap_mpjpe", "rec_mpjpe", "rec_limb", "clean_rec_limb",
                "sensor_ori_err_deg", "sensor_acc_err_ms2", "disp_err_fault_cm", "disp_err_clean_cm", "gap_ang", "gap_sip"):
        x = m.loc[v][col].values
        f[f"{col}_{v}"], f[f"{col}_{v}_sd"] = float(x.mean()), float(x.std())
# ---- paired contrasts per seed
for a, b in (("D", "B"), ("C", "A"), ("D", "C"), ("B", "A"), ("D", "E"), ("E", "B")):
    for col in ("gap_limb", "gap_mpjpe", "rec_limb", "rec_mpjpe", "disp_err_fault_cm", "gap_ang"):
        d = []
        wins = []
        for s in seeds:
            ta = tr[(tr.variant == a) & (tr.seed == s)].sort_values("trial")[col].values
            tb = tr[(tr.variant == b) & (tr.seed == s)].sort_values("trial")[col].values
            d.append((ta - tb).mean())
            wins.append(((ta - tb) < 0).mean())
        f[f"{a}-{b}_{col}"] = float(np.mean(d))
        f[f"{a}-{b}_{col}_sd"] = float(np.std(d))
        f[f"{a}-{b}_{col}_seedsfav"] = int(sum(x < 0 for x in d))
        f[f"{a}-{b}_{col}_trialwin"] = float(np.mean(wins))
# per limb (affected-limb error, seed mean) and shares
lim = tr.groupby(["variant", "sensor", "seed"]).gap_limb.mean().groupby(["variant", "sensor"]).mean()
for (v, s_), x in lim.items():
    f[f"limb_{v}_{s_}"] = float(x)
f["n_trials"] = int(len(tr) / (5 * len(seeds)))
f["n_trials_sd"] = 0
ctr = pd.read_csv(R / "reports/tables/contrasts.csv") if (R / "reports/tables/contrasts.csv").exists() else None
if (R / "reports/noise_probe.json").exists():
    f["noise"] = json.loads((R / "reports/noise_probe.json").read_text())
if (R / "reports/runtime.json").exists():
    f["runtime"] = json.loads((R / "reports/runtime.json").read_text())
act = pd.read_csv(R / "reports/tables/clean_mpjpe_by_activity.csv") if (R / "reports/tables/clean_mpjpe_by_activity.csv").exists() else None
if act is not None:
    f["activity"] = act.set_index("activity").to_dict()
(R / "reports/deck_facts.json").write_text(json.dumps(f, indent=1))
for k in sorted(f):
    if isinstance(f[k], float) and not k.endswith("_sd"):
        print(f"{k:40s} {f[k]:.3f}")
