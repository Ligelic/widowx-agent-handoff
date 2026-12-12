#!/usr/bin/env bash
set -euo pipefail
cd "${WIDOWX_PROJECT_ROOT:-$PWD}"
batch=inner-monologue-visual-20261210
out="results/$batch"
kind="$1"
layout=config/formal_layouts.json
groups=(base-rp base-rb v3-rp v3-rb)
declare -A running=()
if [[ "$kind" == cpu ]]; then
  groups+=(base-qwen v3-qwen base-direct v3-direct)
fi
printf 'group\tadapter\tpolicy\tgpu\tinference_device\tport\tpid\n' > "$out/$kind-jobs.tsv"

for i in "${!groups[@]}"; do
  group=${groups[i]}
  adapter=-
  [[ "$group" != v3-* ]] || adapter=checkpoints/midterm-v3
  case "$group" in
    *-rp) policy=inner-monologue-roboprogress ;;
    *-rb) policy=inner-monologue-rynnbrain ;;
    *-qwen) policy=inner-monologue ;;
    *-direct) policy=direct ;;
  esac
  port=$((18950 + i))
  cpu_first=$((8 + i * 22))
  cpu_last=$((cpu_first + 17))
  use_device=cuda:0
  if [[ "$kind" == cpu ]]; then
    use_device=cpu
    slot=$i
    port=$((19410+i))
  else
    slot=
    while [[ -z "$slot" ]]; do
      while IFS=, read -r candidate memory util; do
        pid="${running[$candidate]:-}"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then continue; fi
        if (( memory >= 34000 && util < 10 )); then
          slot="$candidate"
          break
        fi
      done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
      if [[ -z "$slot" ]]; then sleep 20; fi
    done
  fi
  (
    status=0
    RECONFIGURE_EACH_EPISODE=1 CUDA_VISIBLE_DEVICES="$slot" OPENVLA_DEVICE="$use_device" VIDEO_DEVICE="$use_device" \
      OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=2 VIDEO_THREADS=10 \
      taskset -c "$cpu_first-$cpu_last" bash scripts/run_eval.sh "$batch-$kind-$group" "$adapter" "$policy" \
        "$layout" 10 "$port" || status=$?
    printf '%s\n' "$status" > "$out/$kind-$group.exit"
    exit "$status"
  ) </dev/null > "$out/$kind-$group.log" 2>&1 &
  running[$slot]=$!
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$group" "$adapter" "$policy" "$slot" "$use_device" "$port" "$!" >> "$out/$kind-jobs.tsv"
done
wait
for group in "${groups[@]}"; do
  [[ "$(cat "$out/$kind-$group.exit")" == 0 ]]
done
python3 "$out/compare.py" "$kind"
