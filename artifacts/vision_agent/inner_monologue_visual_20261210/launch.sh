#!/usr/bin/env bash
set -euo pipefail
cd "${WIDOWX_PROJECT_ROOT:-$PWD}"
batch=inner-monologue-visual-20261210
out="results/$batch"
kind="$1"
if [[ "$kind" == smoke ]]; then
  slots=(cpu cpu cpu cpu)
  layout=config/formal_layouts.json
  episodes=1
else
  layout=config/formal_layouts.json
  episodes=10
  while :; do
    mapfile -t slots < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
      awk -F, '$2 > 34000 && $3 < 10 { print $1 }')
    if (( ${#slots[@]} >= 4 )); then break; fi
    sleep 25
  done
fi
printf 'group\tadapter\tplanner\tdevice\tport\tpid\n' > "$out/$kind-jobs.tsv"
groups=(base-rp base-rb v3-rp v3-rb)
for i in "${!groups[@]}"; do
  group=${groups[i]}
  adapter=-
  planner=roboprogress
  [[ "$group" != v3-* ]] || adapter=checkpoints/midterm-v3
  [[ "$group" != *-rb ]] || planner=rynnbrain
  slot=${slots[i]}
  policy="inner-monologue-$planner"
  port=$((18950 + i))
  cpu_first=$((16 + i * 24))
  cpu_last=$((cpu_first + 19))
  use_device=cuda:0
  if [[ "$kind" == smoke ]]; then use_device=cpu; port=$((19050+i)); fi
  (
    ret=0
    RECONFIGURE_EACH_EPISODE=1 CUDA_VISIBLE_DEVICES="$slot" OPENVLA_DEVICE="$use_device" VIDEO_DEVICE="$use_device" \
      OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 VIDEO_THREADS=12 \
      taskset -c "$cpu_first-$cpu_last" bash scripts/run_eval.sh "$batch-$kind-$group" "$adapter" "$policy" \
        "$layout" "$episodes" "$port" || ret=$?
    printf '%s\n' "$ret" > "$out/$kind-$group.exit"
    exit "$ret"
  ) </dev/null > "$out/$kind-$group.log" 2>&1 &
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$group" "$adapter" "$planner" "$slot" "$port" "$!" >> "$out/$kind-jobs.tsv"
done
wait
