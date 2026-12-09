#!/usr/bin/env bash
set -euo pipefail

runner="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model=$1
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/ultralytics-8.4.113-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export YOLO_CONFIG_DIR="$model/.ultralytics" YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-5}"

run=${2:-"$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run" "$YOLO_CONFIG_DIR"
(cd "$model/weights" && sha256sum -c model_files.sha256)
"$python" "$runner/prepare_coco.py"
"$python" -u "$runner/inference.py" --model "$model" --output "$run/shard_0"
"$python" -u "$runner/aggregate.py" collect "$run" --annotations "$project/dataset/coco2017/annotations/instances_val2017.json"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$runner/aggregate.py" summarize "$run"
