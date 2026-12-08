#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="$(cd -- "$script_dir/../.." && pwd)"
env_parent="${DETECTION_ENV_ROOT:-$model_dir/../../../../env/gaoyonghan/detection}"
venv="${MODEL_ENV_ROOT:-$env_parent/npu-detection-cann850-py311-torch271}"
cann_root="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}"

source "$cann_root/set_env.sh"
source "$venv/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python -m pip install --cache-dir "$env_parent/.pip-cache" --find-links "$env_parent/wheels" \
  -r "$model_dir/requirements.txt"
python "$script_dir/check_environment.py"
