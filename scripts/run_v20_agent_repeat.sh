#!/usr/bin/env bash
set -Eeuo pipefail
ulimit -c 0
P="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# != 4 ]]; then
  echo "Usage: $0 MERGED_V20_MODEL OUTPUT_DIR ACTION_GPU VIDEO_GPU" >&2
  exit 2
fi
MODEL="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
[[ ! -e "$OUT/status" ]] || { echo "Use a new output directory: $OUT" >&2; exit 2; }
MG="$3"
VG="$4"
RG="$VG"
CFG="$P/config/v20_even10_layouts.json"
SIM="$P/.sim/bin/python"
cd "$P"
pids=()
status() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$*" | tee "$OUT/status.tmp" | tee -a "$OUT/history.log"; mv "$OUT/status.tmp" "$OUT/status"; }
cleanup() {
  local rc=$?
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if ((rc)); then status "FAILED exit=$rc phase=${phase:-startup}"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export VK_ICD_FILENAMES="$P/config/nvidia_egl.json" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl DISPLAY=
export PYTHONPATH="$P/external/SimplerEnv:$P/external/ManiSkill2_real2sim"
read -r AP VP IP < <("$SIM" - <<'PY'
import socket
from contextlib import ExitStack
with ExitStack() as stack:
    sockets = [stack.enter_context(socket.socket()) for _ in range(3)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    print(*(s.getsockname()[1] for s in sockets))
PY
)
{
  printf 'base_config=%s\nmerged_model=%s\nopenvla_gpu=%s\nroboprogress_gpu=%s\ninner_monologue_gpu=%s\nports=%s,%s,%s\n' "$CFG" "$MODEL" "$MG" "$VG" "$RG" "$AP" "$VP" "$IP"
  printf 'upstream=07ab55319cd3f8a8f03126988d481ecd65d5d291\nadapter_sha256=63e05836a243ee87efc76d773cabcef32028de7d434e6f4634a3850db46b63ef\nseeds=0,17,42\nlayout_ids=0,6,8,10,12,14,16,18,20,22\nreconfigure=true\nopenvla_decoding=greedy\ncustom=RoboProgress/guarded\nsource=Inner Monologue/RynnBrain 1.1 2B/Qwen2.5-1.5B-Instruct\n'
  sha256sum "$P/scripts/run_v20_agent_repeat.sh" "$CFG" "$MODEL/config.json" "$P/scripts/serve_openvla_v20.py" scripts/evaluate_openvla_widowx.py scripts/widowx_vision_agent.py scripts/widowx_inner_monologue.py scripts/serve_video_feedback.py
} >"$OUT/provenance.txt"
status "STARTING_SERVICES openvla_gpu=$MG roboprogress_gpu=$VG inner_monologue_gpu=$RG"
CUDA_VISIBLE_DEVICES="$MG" "$P/.openvla/bin/python" "$P/scripts/serve_openvla_v20.py" --model "$MODEL" --port "$AP" --device cuda:0 >"$OUT/model.log" 2>&1 &
pids+=("$!")
env -u PYTHONNOUSERSITE CUDA_VISIBLE_DEVICES="$VG" HF_HUB_DISABLE_PROGRESS_BARS=1 \
  PYTHONPATH="$P/external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f" \
  "$P/.roboprogress/bin/python" scripts/serve_video_feedback.py --model roboprogress --port "$VP" --device cuda:0 --threads 4 >"$OUT/roboprogress.log" 2>&1 &
pids+=("$!")
env -u PYTHONNOUSERSITE CUDA_VISIBLE_DEVICES="$RG" HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH= \
  "$P/.rynnbrain52/bin/python" scripts/serve_video_feedback.py --model rynnbrain \
  --inner-planner models/qwen25-15b-instruct-989aa79 --port "$IP" --device cuda:0 --threads 4 >"$OUT/inner-monologue.log" 2>&1 &
pids+=("$!")
printf '%s\n' "${pids[@]}" >"$OUT/service-pids"
ready() {
  local pid="$1" p="$2"
  for _ in $(seq 1 180); do
    if ! kill -0 "$pid" 2>/dev/null; then echo "service exit: $pid"; return 1; fi
    if curl -fsS --max-time 3 "http://127.0.0.1:$p/" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}
phase=services
ready "${pids[0]}" "$AP"
ready "${pids[1]}" "$VP"
ready "${pids[2]}" "$IP"
for seed in 0 17 42; do
  round="$OUT/seed-$seed"
  mkdir -p "$round"
  "$SIM" - "$CFG" "$round/eval_config.json" "$seed" <<'PY'
from pathlib import Path
import json
import sys

template, output, seed = sys.argv[1:]
config = json.loads(Path(template).read_text())
config["protocol"] += f" Repeat experiment: env_seed={seed} per fixed layout."
for episodes in config["tasks"].values():
    for episode in episodes:
        episode["env_seed"] = int(seed)
Path(output).write_text(json.dumps(config, indent=2) + "\n")
PY
  common=(--server "http://127.0.0.1:$AP/" --model-label v20_trainacc_even10 --eval-config "$round/eval_config.json"
    --episodes 10 --max-episode-steps 60 --control-freq 5 --image-size 256 --reconfigure-each-episode)
  case "$seed" in
    0) order=(direct vision-roboprogress inner-monologue);;
    17) order=(vision-roboprogress inner-monologue direct);;
    42) order=(inner-monologue direct vision-roboprogress);;
  esac
  for mode in "${order[@]}"; do
    phase="seed-$seed/$mode"
    opt=()
    case "$mode" in
      vision-roboprogress) opt=(--vision-schedule guarded --video-server "http://127.0.0.1:$VP/");;
      inner-monologue) opt=(--video-server "http://127.0.0.1:$IP/");;
    esac
    status "RUNNING $phase"
    CUDA_VISIBLE_DEVICES="$MG" "$SIM" scripts/evaluate_openvla_widowx.py "${common[@]}" \
      --policy "$mode" "${opt[@]}" --output-dir "$round/$mode" >"$round/$mode.log" 2>&1
    status "FINISHED $phase"
  done
  phase="seed-$seed/compare"
  "$SIM" scripts/compare_rollouts.py "$round/direct/summary.json" "$round/vision-roboprogress/summary.json" \
    "$round/inner-monologue/summary.json" --output-dir "$round/compare"
done
phase=aggregate
"$SIM" "$P/scripts/summarize_v20_repeats.py" "$OUT"
status COMPLETE
