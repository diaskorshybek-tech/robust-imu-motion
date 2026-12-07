#!/usr/bin/env bash
# Install dependencies, download LAFAN1 (CC BY-NC-ND 4.0) and build the 60 Hz virtual-IMU splits.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -r requirements.txt
mkdir -p data/raw && cd data/raw
if [ ! -d lafan1 ]; then
  curl -L -o lafan1.zip https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip
  mkdir -p lafan1 && unzip -q lafan1.zip -d lafan1
fi
cd ../..
python -m src.data.build_dataset --bvh_dir data/raw/lafan1 --out data/processed
python -m pytest -q tests
