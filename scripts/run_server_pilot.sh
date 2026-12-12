#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TF_CPP_MIN_LOG_LEVEL=2
part="${1:?usage: run_server_pilot.sh eval|train}"
case "$part" in eval|train) ;; *) exit 2;; esac
mkdir -p logs
exec 9>"logs/pilot-$part.lock"
flock -n 9

wait_for() {
  local label=$1
  shift
  local deadline=$((SECONDS + 5400))
  echo "Waiting for $label at $(date -Is)"
  until "$@"; do
    if (( SECONDS >= deadline )); then echo "Timed out waiting for $label" >&2; return 1; fi
    sleep 15
  done
  echo "Ready: $label at $(date -Is)"
}
models_present() {
  test -s models/openvla-7b/model-00001-of-00003.safetensors &&
    test -s models/openvla-7b/model-00002-of-00003.safetensors &&
    test -s models/openvla-7b/model-00003-of-00003.safetensors &&
    test -s checkpoints/midterm-v3/adapter_model.safetensors
}
bridge_present() {
  [[ $(find downloads/bridge -type f -name '*.tfrecord-*' ! -name '*.part' | wc -l) -ge 9 ]]
}

wait_for "offline wheel bundle" test -s downloads/wheels-ready
if [[ "$part" == eval ]]; then
  bash scripts/setup_server.sh sim
  wait_for "verified weights" models_present
  bash scripts/run_eval.sh pilot-base - direct config/dev_layouts.json 2 18764
  bash scripts/run_eval.sh pilot-v3 checkpoints/midterm-v3 direct,fixed,affordance config/dev_layouts.json 2 18765
  .sim/bin/python scripts/compare_rollouts.py results/pilot-base/direct/summary.json \
    results/pilot-v3/{direct,fixed,affordance}/summary.json --output-dir results/pilot-comparison
else
  bash scripts/setup_server.sh train
  wait_for "Bridge pilot data" bridge_present
  .openvla/bin/python -u scripts/prepare_bridge_pilot.py
  wait_for "verified weights" models_present
  bash scripts/train_pilot.sh task_control
  bash scripts/train_pilot.sh task_skills
fi
