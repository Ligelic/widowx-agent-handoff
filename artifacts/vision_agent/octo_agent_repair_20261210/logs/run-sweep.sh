#!/usr/bin/env bash
set -euo pipefail
run=octo-agent-repair-20261210
logs="logs/$run"
out="results/$run"
mkdir -p "$out"
export ACTION_BACKEND=octo OCTO_JAX_PLATFORM=cpu COLLECT_GRASP=0 RECONFIGURE_EACH_EPISODE=1
declare -a pids=()
launch() {
  local label="$1" mode="$2" schedule="$3" history="$4" gpu="$5" port="$6" cores="$7" config="$8" count="$9"
  (
    status=0
    CUDA_VISIBLE_DEVICES="$gpu" VISION_SCHEDULE="$schedule" OCTO_KEEP_HISTORY="$history" taskset -c "$cores"       bash scripts/run_eval.sh "$run-$label" - "$mode" "$config" "$count" "$port" || status=$?
    printf '%s\n' "$status" > "$logs/$label.exit"
    exit "$status"
  ) > "$logs/$label.log" 2>&1 &
  pids+=("$!")
  printf '%s %-15s pid=%s\n' "$(date -Is)" "$label" "$!"
}
formal=config/formal_layouts.json
supp=config/octo_repair_supplement.json
launch direct direct legacy 0 0 18950 0-15 "$formal" 10
launch supplement-direct direct legacy 0 5 18955 80-95 "$supp" 6
smoke="results/$run-smoke/vision-roboprogress/summary.json"
smoke_pid=$(cat "$logs/smoke.pid")
for i in $(seq 1 100); do
  if [[ -s "$smoke" ]]; then break; fi
  if ! kill -0 "$smoke_pid" 2>/dev/null; then cat "$logs/smoke.log" >&2; exit 1; fi
  sleep 2
done
.sim/bin/python - "$smoke" <<'PY'
import json, sys
from pathlib import Path
run=json.loads(Path(sys.argv[1]).read_text())
s=run["summary"]
assert s["episodes"]==s["valid_episodes"]==2
assert s["vision_schedule"]=="guarded" and s["octo_keep_history"] is True
assert all(r["control_steps"]>0 and not r["exception"] for r in run["episodes"])
print("Development checks:",[(r["task"],r["control_steps"],r["success"]) for r in run["episodes"]])
PY
sha256sum "$formal" "$supp" scripts/{run_eval.sh,serve_octo.py,evaluate_openvla_widowx.py,widowx_vision_agent.py,serve_video_feedback.py,compare_rollouts.py} models/octo-small-1.5/300000/default/checkpoint > "$out/protocol.sha256"
launch rp-no-timer vision-roboprogress no-timer 0 1 18951 16-31 "$formal" 10
launch rp-guarded vision-roboprogress guarded 0 2 18952 32-47 "$formal" 10
launch rp-history vision-roboprogress guarded 1 3 18953 48-63 "$formal" 10
launch rb-history vision-rynnbrain guarded 1 4 18954 64-79 "$formal" 10
launch supplement-rp vision-roboprogress guarded 1 6 18956 96-111 "$supp" 6
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit "$status"; fi
prev=results/octo-agent-20261210
.openvla/bin/python scripts/compare_rollouts.py   "results/$run-direct/direct/summary.json"   "$prev-direct/direct/summary.json"   "$prev-vision-roboprogress/vision-roboprogress/summary.json"   "$prev-vision-rynnbrain/vision-rynnbrain/summary.json"   "results/$run-rp-no-timer/vision-roboprogress/summary.json"   "results/$run-rp-guarded/vision-roboprogress/summary.json"   "results/$run-rp-history/vision-roboprogress/summary.json"   "results/$run-rb-history/vision-rynnbrain/summary.json"   --output-dir "$out/formal"
.openvla/bin/python scripts/compare_rollouts.py   "results/$run-supplement-direct/direct/summary.json"   "results/$run-supplement-rp/vision-roboprogress/summary.json"   --output-dir "$out/supplement"
printf 'Completed at %s\n' "$(date -Is)"
