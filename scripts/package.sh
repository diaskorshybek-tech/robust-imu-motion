#!/usr/bin/env bash
# Build the source-code archive for submission: code, configs, manifests, tests, checkpoints,
# logs, per-trial results, tables, figures and animations. LAFAN1-derived arrays are excluded
# (CC BY-NC-ND: no redistribution of derivatives); scripts/setup.sh rebuilds them.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-../Final_20252005_20242007_source.zip}
rm -f "$OUT"
zip -qr "$OUT" README.md requirements.txt configs src tests scripts \
    data/manifests reports runs/pose runs/repair runs/evaluation runs/logs \
    -x '*/__pycache__/*' -x '*.pyc' -x 'reports/deck_draft.md' -x 'runs/eval_smoke/*' -x 'runs/report_preview/*' -x 'runs/evaluation/clean_*.npz'
python3 - "$OUT" << 'EOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
n = len(z.namelist()); size = sum(i.compress_size for i in z.infolist())
print(f"{sys.argv[1]}: {n} files, {size / 1e6:.1f} MB")
EOF
