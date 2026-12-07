"""Online cost: per-frame latency on this CPU (1 thread, batch 1), reported separately
from buffering (look-ahead 5 frames = 83 ms at 60 Hz).

python -m src.evaluation.runtime --out reports/runtime.json
"""
import argparse
import json
import platform
import time

import torch

from .. import contracts as C
from ..faults.schedule import gap_age, hold_fill
from ..models.nets import GRURepair, PoseNet, TranslationHeads, count_params


def bench(fn, n=300, warm=30):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/runtime.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    x = torch.randn(1, C.WIN, 72)
    res = {"hardware": platform.processor() or platform.machine(), "threads": 1, "torch": torch.__version__,
           "lookahead_frames": C.FUTURE, "lookahead_ms": round(C.FUTURE / C.FPS * 1000, 1),
           "window_frames": [C.PAST, C.FUTURE]}
    heads = TranslationHeads().eval()
    for arch in ("lstm", "transformer"):
        m = PoseNet(arch).eval()
        res[arch] = {"pose_params": count_params(m), "head_params": count_params(heads),
                     "ms_per_frame_pose": round(bench(lambda: m(x)), 3),
                     "ms_per_frame_pose_heads": round(bench(lambda: heads(x, m(x))), 3)}
    gru = GRURepair().eval()
    h = None
    xs, ms = torch.randn(1, 1, 72), torch.ones(1, 1, 6, dtype=torch.bool)
    ms[..., 0] = False
    res["gru"] = {"params": count_params(gru),
                  "ms_per_step": round(bench(lambda: gru(xs, ms, gap_age(ms), h)), 3),
                  "ms_restart_40_frame_history": round(bench(lambda: gru(hold_fill(torch.randn(1, 41, 72),
                                                                torch.ones(1, 41, 6, dtype=torch.bool)),
                                                                torch.ones(1, 41, 6, dtype=torch.bool),
                                                                torch.zeros(1, 41, 6)), n=100), 3)}
    print(json.dumps(res, indent=1))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
