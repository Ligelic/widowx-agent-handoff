#!/usr/bin/env bash
set -euo pipefail
cd "${WIDOWX_PROJECT_ROOT:-$PWD}"
batch=visual-planning-20261210
out="results/$batch"
set_name=config/formal_layouts.json
sha256sum "$set_name" checkpoints/midterm-v3/adapter_model.safetensors \
  scripts/{widowx_vision_agent,visual_skill_planning,serve_video_feedback,evaluate_openvla_widowx}.py \
  scripts/run_eval.sh > "$out/protocol.sha256"
printf 'group\tadapter\taction_backend\tvision_model\tgpu\tport\tpid\n' > "$out/jobs.tsv"
start() {
  local group="$1" adapter="$2" backend="$3" model="$4" gpu="$5" port="$6"
  (
    status=0
    CUDA_VISIBLE_DEVICES="$gpu" ACTION_BACKEND="$backend" OCTO_KEEP_HISTORY=1 \
      OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      VISION_SCHEDULE=model-plan RECONFIGURE_EACH_EPISODE=1 \
      bash scripts/run_eval.sh "$batch-$group" "$adapter" "vision-$model" "$set_name" 10 "$port" || status=$?
    printf '%s\n' "$status" > "$out/$group.exit"
    exit "$status"
  ) </dev/null > "$out/$group.log" 2>&1 &
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$group" "$adapter" "$backend" "$model" "$gpu" "$port" "$!" >> "$out/jobs.tsv"
}
start base-rp - openvla roboprogress 0 18860
start base-rb - openvla rynnbrain 1 18861
start v3-rp checkpoints/midterm-v3 openvla roboprogress 2 18862
start v3-rb checkpoints/midterm-v3 openvla rynnbrain 3 18863
start octo-rp - octo roboprogress 4 18864
start octo-rb - octo rynnbrain 5 18865
wait
