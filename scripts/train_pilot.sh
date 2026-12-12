#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export PYTHONNOUSERSITE=1
recipe="${1:?usage: train_pilot.sh task_control|task_skills}"
case "$recipe" in task_control|task_skills) ;; *) exit 2;; esac
test -s data/bridge_pilot/train.csv
test -s data/bridge_pilot/val.csv
.openvla/bin/python -u scripts/finetune_openvla_bridge.py \
  --data-dir data/bridge_pilot --train-csv data/bridge_pilot/train.csv \
  --val-csv data/bridge_pilot/val.csv --extra-data-dir data/bridge_pilot_no_extra \
  --init-adapter checkpoints/midterm-v3 --recipe "$recipe" --skip-merge \
  --max-steps 40 --grad-accumulation-steps 4 --learning-rate 3e-5 --warmup-steps 5 \
  --val-interval 10 --val-samples 32 --early-stop-patience 10 --early-stop-delta 0 --seed 42 \
  --output-dir "checkpoints/pilot-$recipe" --log-path "logs/pilot-$recipe.jsonl"
