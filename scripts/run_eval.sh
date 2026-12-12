#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export PYTHONNOUSERSITE=1
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-$root/config/nvidia_egl.json}"
export PYTHONPATH="$root/external/SimplerEnv:$root/external/ManiSkill2_real2sim"
if [[ $# -ne 6 ]]; then
  echo "usage: $0 LABEL ADAPTER_OR_- POLICIES CONFIG EPISODES PORT" >&2
  exit 2
fi
label="$1"; adapter="$2"; modes="$3"; config="$4"; episodes="$5"; port="$6"
model_python="${OPENVLA_PYTHON:-$root/.openvla/bin/python}"
sim_python="${SIMPLER_PYTHON:-$root/.sim/bin/python}"
run_dir="$root/results/$label"
mkdir -p "$run_dir"
adapter_args=()
eval_args=()
gpt_planner_pid=""
octo_args=()
if [[ "${VISION_SCHEDULE:-legacy}" != legacy ]]; then eval_args+=(--vision-schedule "$VISION_SCHEDULE"); fi
if [[ "${OCTO_KEEP_HISTORY:-0}" == 1 ]]; then octo_args+=(--keep-history); fi
if [[ "$adapter" != "-" ]]; then adapter_args=(--adapter "$adapter"); fi
if [[ "${COLLECT_GRASP:-0}" == "1" ]]; then eval_args+=(--collect-grasp); fi
if [[ "${RECONFIGURE_EACH_EPISODE:-0}" == "1" ]]; then eval_args+=(--reconfigure-each-episode); fi
if [[ "$modes" == *vision-rule* || "$modes" == *vision-llm* ]]; then
  adapter_args+=(--grasp-model "${GRASP_MODEL:?Set GRASP_MODEL to the trained grasp checkpoint}")
fi
if [[ "$modes" == *vision-llm* && "${GPT_PLANNER:-0}" != "1" ]]; then
  adapter_args+=(--planner-model "${PLANNER_MODEL:?Set PLANNER_MODEL to the local Qwen model}"
                 --planner-device "${PLANNER_DEVICE:-cuda:0}")
fi
case "${ACTION_BACKEND:-openvla}" in
  octo)
    if [[ "$adapter" != "-" || ${#adapter_args[@]} -ne 0 ]]; then
      echo "Octo supports the frozen checkpoint and video feedback policies" >&2; exit 2
    fi
    eval_args+=(--action-backend octo)
    env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="${OCTO_JAX_PLATFORM:-cpu}" \
      PYTHONPATH="$root/external/octo-241fb35:$root/external/octo-course-source/scripts" \
      "$root/.octo/bin/python" scripts/serve_octo.py --port "$port" "${octo_args[@]}" > "$run_dir/model.log" 2>&1 & ;;
  openvla)
    "$model_python" scripts/serve_openvla.py --model models/openvla-7b --port "$port" --device "${OPENVLA_DEVICE:-cuda:0}" "${adapter_args[@]}" > "$run_dir/model.log" 2>&1 & ;;
  *) echo "Unknown action backend: $ACTION_BACKEND" >&2; exit 2 ;;
esac
pid=$!
video_pid=""
visual_planner_pid=""
cleanup() {
  if [[ -n "$visual_planner_pid" ]]; then kill "$visual_planner_pid" 2>/dev/null || true; wait "$visual_planner_pid" 2>/dev/null || true; fi
  if [[ -n "$gpt_planner_pid" ]]; then kill "$gpt_planner_pid" 2>/dev/null || true; wait "$gpt_planner_pid" 2>/dev/null || true; fi
  if [[ -n "$video_pid" ]]; then kill "$video_pid" 2>/dev/null || true; wait "$video_pid" 2>/dev/null || true; fi
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for i in $(seq 1 240); do
  if ! kill -0 "$pid" 2>/dev/null; then cat "$run_dir/model.log" >&2; exit 1; fi
  if curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then echo "OpenVLA service readiness timed out" >&2; exit 1; fi
IFS=',' read -ra policies <<< "$modes"
for policy in "${policies[@]}"; do
  dest="$run_dir/$policy"
  if [[ -e "$dest/summary.json" ]]; then echo "Run already exists: $dest" >&2; exit 2; fi
  video_args=()
  if [[ "${GPT_PLANNER:-0}" == "1" && ( "$policy" == "vision-llm" || "$policy" == "inner-monologue" ) ]]; then
    if [[ -z "${GETOKEN_API_KEY:-}" || -z "${GETOKEN_API_URL:-}" ]]; then
      echo "GETOKEN_API_KEY and GETOKEN_API_URL are required" >&2; exit 2
    fi
    gpt_port=$((port + 300))
    env GETOKEN_MODEL="${GETOKEN_MODEL:-gpt-6.1-sol}" GETOKEN_USAGE_LOG="$run_dir/gpt-api-usage.jsonl" "$sim_python" scripts/openai_compat_planner.py --port "$gpt_port" > "$run_dir/gpt-planner.log" 2>&1 &
    gpt_planner_pid=$!
    ready=0
    for i in $(seq 1 120); do
      if ! kill -0 "$gpt_planner_pid" 2>/dev/null; then cat "$run_dir/gpt-planner.log" >&2; exit 1; fi
      if curl -fsS "http://127.0.0.1:$gpt_port/" >/dev/null 2>&1; then ready=1; break; fi
      sleep 2
    done
    if [[ "$ready" != 1 ]]; then echo "GPT planner readiness timed out" >&2; exit 1; fi
    eval_args+=(--planner-server "http://127.0.0.1:$gpt_port/")
  fi
  video_model=""
  video_options=()
  case "$policy" in
    vision-roboprogress)
      video_model=roboprogress
      video_python="$root/.roboprogress/bin/python"
      video_path="$root/external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f" ;;
    vision-rynnbrain|inner-monologue|inner-monologue-roboprogress|inner-monologue-rynnbrain)
      video_model=rynnbrain
      video_python="$root/.rynnbrain52/bin/python"
      video_path=""
      if [[ "$policy" == inner-monologue && "${GPT_PLANNER:-0}" != "1" ]]; then
        video_options=(--inner-planner models/qwen25-15b-instruct-989aa79)
      fi ;;
  esac
  if [[ -n "$video_model" ]]; then
    video_cuda="${CUDA_VISIBLE_DEVICES:-0}"
    if [[ "${VIDEO_DEVICE:-cuda:0}" == cpu ]]; then video_cuda=-1; fi
    video_port=$((port + 100))
    env -u PYTHONNOUSERSITE CUDA_VISIBLE_DEVICES="$video_cuda" HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH="$video_path" \
      "$video_python" scripts/serve_video_feedback.py --model "$video_model" --port "$video_port" \
      --device "${VIDEO_DEVICE:-cuda:0}" --threads "${VIDEO_THREADS:-4}" "${video_options[@]}" \
      > "$run_dir/$policy-service.log" 2>&1 &
    video_pid=$!
    ready=0
    for i in $(seq 1 120); do
      if ! kill -0 "$video_pid" 2>/dev/null; then cat "$run_dir/$policy-service.log" >&2; exit 1; fi
      if curl -fsS "http://127.0.0.1:$video_port/" >/dev/null 2>&1; then ready=1; break; fi
      sleep 2
    done
    if [[ "$ready" != 1 ]]; then echo "Video service readiness timed out" >&2; exit 1; fi
    video_args=(--video-server "http://127.0.0.1:$video_port/")
    if [[ "$policy" == inner-monologue-rynnbrain ]]; then
      video_args+=(--visual-planner-server "http://127.0.0.1:$video_port/")
    elif [[ "$policy" == inner-monologue-roboprogress ]]; then
      planner_port=$((port + 200))
      env -u PYTHONNOUSERSITE CUDA_VISIBLE_DEVICES="$video_cuda" HF_HUB_DISABLE_PROGRESS_BARS=1 \
        PYTHONPATH="$root/external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f" \
        "$root/.roboprogress/bin/python" scripts/serve_video_feedback.py --model roboprogress --port "$planner_port" \
        --device "${VIDEO_DEVICE:-cuda:0}" --threads "${VIDEO_THREADS:-4}" > "$run_dir/$policy-planner.log" 2>&1 &
      visual_planner_pid=$!
      ready=0
      for i in $(seq 1 120); do
        if ! kill -0 "$visual_planner_pid" 2>/dev/null; then cat "$run_dir/$policy-planner.log" >&2; exit 1; fi
        if curl -fsS "http://127.0.0.1:$planner_port/" >/dev/null 2>&1; then ready=1; break; fi
        sleep 2
      done
      if [[ "$ready" != 1 ]]; then echo "Visual planner readiness timed out" >&2; exit 1; fi
      video_args+=(--visual-planner-server "http://127.0.0.1:$planner_port/")
    fi
  fi
  "$sim_python" scripts/evaluate_openvla_widowx.py \
    --server "http://127.0.0.1:$port/" --model-label "$label" \
    --eval-config "$config" --episodes "$episodes" --policy "$policy" --output-dir "$dest" "${eval_args[@]}" "${video_args[@]}" \
    | tee "$run_dir/$policy.log"
  if [[ -n "$visual_planner_pid" ]]; then kill "$visual_planner_pid"; wait "$visual_planner_pid" || true; visual_planner_pid=""; fi
  if [[ -n "$video_pid" ]]; then kill "$video_pid"; wait "$video_pid" || true; video_pid=""; fi
  if [[ -n "$gpt_planner_pid" ]]; then kill "$gpt_planner_pid"; wait "$gpt_planner_pid" || true; gpt_planner_pid=""; fi
done
