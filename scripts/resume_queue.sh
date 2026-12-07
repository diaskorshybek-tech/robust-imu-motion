#!/usr/bin/env bash
# Recovery queue after out-of-memory events (2026-12-07): re-runs only what was lost.
# Exactly two lanes -> at most two heavy (~2 GB) processes at once on this 2-core machine.
set -u
cd "$(dirname "$0")/.."
waitfor() { while [ ! -f "$1" ]; do sleep 20; done; }
# lane 1 starts when the running LSTM s2 job finishes
( waitfor runs/pose/lstm_s2/meta.json
  python3 -m src.evaluation.evaluate --seeds 0 --variants C,D,E --threads 1 --reuse_clean > runs/logs/eval_s0_CDE.txt 2>&1
  python3 -m src.training.train_pose --arch lstm --seed 1 --iters 1500 --head_iters 600 --out runs/pose/lstm_s1 \
      > runs/logs/pose_lstm_s1.txt 2>&1
  python3 -m src.training.train_repair --seed 1 --out runs/repair/s1 > runs/logs/repair_s1.txt 2>&1
  python3 -m src.evaluation.evaluate --seeds 1 --threads 1 > runs/logs/eval_s1.txt 2>&1
  echo done > runs/logs/lane1.done ) &
# lane 2 starts when the running Transformer s2 job finishes
( waitfor runs/pose/transformer_s2/meta.json
  waitfor runs/pose/lstm_s2/meta.json
  python3 -m src.training.train_repair --seed 2 --out runs/repair/s2 > runs/logs/repair_s2.txt 2>&1
  python3 -m src.evaluation.evaluate --seeds 2 --threads 1 > runs/logs/eval_s2.txt 2>&1
  python3 -m src.evaluation.noise_probe --seed 0 > runs/logs/noise_probe.txt 2>&1
  for k in outage typical difficult; do python3 -m src.viz.animate --kind $k --seed 0 > runs/logs/anim_$k.txt 2>&1; done
  echo done > runs/logs/lane2.done ) &
wait
