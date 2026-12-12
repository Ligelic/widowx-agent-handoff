#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.."
wheel_dir="$PWD/downloads/wheels"
torch_parent="$HOME/anaconda3/envs/vis_mem/bin/python"
mkvenv() {
  local location=$1
  shift
  if [[ ! -x "$location/bin/python" ]]; then "$@" "$location"; fi
}
part="${1:-all}"
if [[ "$part" == all || "$part" == model ]]; then
  mkvenv .openvla "$torch_parent" -m venv --system-site-packages
  .openvla/bin/python -m pip install --no-index --find-links "$wheel_dir" --no-deps --ignore-installed -r config/model_deps.txt
  .openvla/bin/python -c 'import torch, transformers, timm, peft; print(torch.__version__, transformers.__version__, timm.__version__, peft.__version__); assert torch.cuda.is_available()'
fi
if [[ "$part" == all || "$part" == sim ]]; then
  mkvenv .sim "$HOME/anaconda3/envs/hf/bin/python" -m venv
  .sim/bin/python -m pip install --no-index --find-links "$wheel_dir" -r config/sim_deps.txt
  for key in SimplerEnv ManiSkill2_real2sim; do
    case "$key" in SimplerEnv) archive=simpler;; *) archive=maniskill;; esac
    mkdir -p "external/$key"
    tar -xzf "downloads/$archive.tar.gz" -C "external/$key" --strip-components=1
  done
  export PYTHONPATH="$PWD/external/SimplerEnv:$PWD/external/ManiSkill2_real2sim"
  export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-$PWD/config/nvidia_egl.json}"
  export TF_CPP_MIN_LOG_LEVEL=2
  export DISPLAY=
  export PATH="$PWD/.sim/bin:$PATH"
  .sim/bin/python scripts/smoke_sim.py
fi
if [[ "$part" == train ]]; then
  .openvla/bin/python -m pip install --no-index --find-links "$wheel_dir" -r config/train_deps.txt
  .openvla/bin/python -c 'import tensorflow as tf, tensorflow_datasets as tfds; print(tf.__version__, tfds.__version__)'
fi
