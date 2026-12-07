#!/usr/bin/env bash
# Held-out evaluation of A-E for all seeds, online cost, tables, figures and animations.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.evaluation.evaluate --seeds 0 1 2
python -m src.evaluation.runtime --out reports/runtime.json
python -m src.evaluation.report --seeds 0 1 2
python -m src.viz.sensor_example --seed 0
for k in outage typical difficult; do python -m src.viz.animate --kind $k --seed 0; done
