#!/usr/bin/env bash
# Tiny end-to-end gate (package 12): A-E train for a few steps, reload, evaluate one sequence, build a table.
set -euo pipefail
cd "$(dirname "$0")/.."
R=runs/smoke
python -m src.training.train_pose --arch lstm --seed 0 --iters 20 --head_iters 10 --val_every 10 --batch 32 --out $R/pose/lstm_s0
python -m src.training.train_pose --arch transformer --seed 0 --iters 20 --head_iters 10 --val_every 10 --batch 32 --out $R/pose/transformer_s0
python -m src.training.train_repair --seed 0 --pose_root $R/pose --r0_iters 20 --branch_iters 10 --batch 16 --out $R/repair/s0
python -m src.evaluation.evaluate --seeds 0 --max_seqs 1 --pose_root $R/pose --repair_root $R/repair --out $R/evaluation
python -m src.evaluation.report --seeds 0 --eval_dir $R/evaluation --pose_root $R/pose --out $R/report
echo "SMOKE OK"
