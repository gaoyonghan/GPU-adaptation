#!/usr/bin/env bash
set -eo pipefail
native_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="$(cd -- "$native_dir/../.." && pwd)"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/activate
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec python -B "$model_dir/inference.py" --csv /data/lijianxu/dataset/fer2013/deadskull7/fer2013.csv "$@"
