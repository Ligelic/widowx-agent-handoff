#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
batch="results/gpt-planner-20261211"
mkdir -p "$batch"
exec 9>"$batch/launch.lock"
flock 9

export GETOKEN_API_KEY="${GETOKEN_API_KEY:?GETOKEN_API_KEY is required at launch}"
export GETOKEN_API_URL="${GETOKEN_API_URL:?GETOKEN_API_URL is required at launch}"
export GETOKEN_MODEL="gpt-6.1-sol"
export GRASP_MODEL="results/vision-agent-dev/grasp_model.pt"
export RECONFIGURE_EACH_EPISODE=1
export GPT_PLANNER=1
export VIDEO_DEVICE=cuda:0
export VIDEO_THREADS=4

wait_gpu() {
  local slot=""
  while true; do
    while IFS=, read -r index free used util; do
      [[ " ${claimed[$index]:-} " == " 1 " ]] && continue
      if (( free >= 34000 && util < 10 )); then slot="$index"; break; fi
    done < <(nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ -n "$slot" ]]; then printf '%s' "$slot"; return; fi
    sleep 30
  done
}

declare -A claimed=()

run_one() {
  local weight="$1" policy="$2" slot="$3" port="$4"
  local adapter="-"
  [[ "$weight" == v3 ]] && adapter=checkpoints/midterm-v3
  local label="gpt-planner-20261211-${weight}-${policy}"
  local log="$batch/${weight}-${policy}.log"
  if [[ -f "$batch/${weight}-${policy}.exit" ]]; then return; fi
  local status=0
  CUDA_VISIBLE_DEVICES="$slot" OPENVLA_DEVICE=cuda:0 VIDEO_DEVICE=cuda:0 \
    OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=2 VIDEO_THREADS=4 \
    bash scripts/run_eval.sh "$label" "$adapter" "$policy" config/formal_layouts.json 10 "$port" \
    > "$log" 2>&1 || status=$?
  printf '%s\n' "$status" > "$batch/${weight}-${policy}.exit"
  return "$status"
}

for weight in base v3; do
  for policy in vision-llm inner-monologue; do
    slot="$(wait_gpu)"
    claimed[$slot]=1
    run_one "$weight" "$policy" "$slot" "$((19800 + RANDOM % 100))" &
    sleep 5
  done
done
wait
