#!/usr/bin/env bash
# Full training schedule on a 2-core CPU: two single-thread lanes.
# Lane A: Transformer backbones. Lane B: LSTM backbones + GRU repair (needs both backbones of a seed).
# Resumable: finished runs (meta.json present) are skipped.
set -u
cd "$(dirname "$0")/.."
ITERS=${ITERS:-1500}; HEAD_ITERS=${HEAD_ITERS:-600}
pose() {  # arch seed
  local d=runs/pose/$1_s$2
  [ -f $d/meta.json ] && return 0
  python3 -m src.training.train_pose --arch $1 --seed $2 --iters $ITERS --head_iters $HEAD_ITERS --out $d > runs/logs/pose_$1_s$2.txt 2>&1
}
repair() {  # seed
  local d=runs/repair/s$1
  [ -f $d/D.pt ] && [ -f $d/C.pt ] && [ -f $d/E.pt ] && return 0
  while [ ! -f runs/pose/transformer_s$1/meta.json ] || [ ! -f runs/pose/lstm_s$1/meta.json ]; do sleep 20; done
  python3 -m src.training.train_repair --seed $1 --out $d > runs/logs/repair_s$1.txt 2>&1
}
mkdir -p runs/logs
( for s in 0 1 2; do pose transformer $s; done; echo LANE_A_DONE > runs/logs/laneA.done ) &
( pose lstm 0; repair 0; pose lstm 1; pose lstm 2; repair 1; repair 2; echo LANE_B_DONE > runs/logs/laneB.done ) &
wait
