#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
MODEL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=/data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/python
EVALUATE=/data/lijianxu/classification/evaluate.py
FER_CSV="${FER_CSV:-/data/lijianxu/dataset/fer2013/deadskull7/fer2013.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$MODEL_DIR/result/manual_m81}"
DEVICE="${DEVICE:-npu:0}"
MAX_IMAGES="${MAX_IMAGES:-0}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
if [[ $# == 1 && ( "$1" == --preflight || "$1" == --describe ) ]]; then
  exec "$PY" -B "$MODEL_DIR/inference/native/run_m81_fer2013.py" "$1" --csv "$FER_CSV" --device "$DEVICE"
fi
[[ $# == 0 && "$MAX_IMAGES" =~ ^[0-9]+$ ]] || exit 2
[[ "${ALLOW_UNVERIFIED_LABELS:-0}" == 1 ]] || {
  echo '类别映射待核实。试跑需设置 ALLOW_UNVERIFIED_LABELS=1。' >&2
  exit 2
}
run_phase() {
  local phase="$1" root="$2" limit="$3"
  shift 3
  "$PY" -B "$MODEL_DIR/inference.py" --phase "$phase" --output-root "$root" --device "$DEVICE"       --csv "$FER_CSV" --allow-unverified-labels --max-images "$limit" "$@"
  "$PY" -B "$EVALUATE" --run-dir "$root"
}
run_phase smoke "$OUTPUT_ROOT/run_smoke" 10
if [[ "$MAX_IMAGES" == 0 ]]; then
  run_phase full "$OUTPUT_ROOT/run_910b_001" 0 --smoke-root "$OUTPUT_ROOT/run_smoke"
elif [[ "$MAX_IMAGES" != 10 ]]; then
  run_phase smoke "$OUTPUT_ROOT/run_smoke_subset" "$MAX_IMAGES"
fi
