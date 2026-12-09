#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$model/source/yolov13:$project/detection/ludongxiao/environment/.runtime/ultralytics-8.4.113-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export YOLO_CONFIG_DIR="$model/.ultralytics" YOLO_AUTOINSTALL=false
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-4}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${1:-"$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run" "$YOLO_CONFIG_DIR"
(cd "$model/weights" && sha256sum -c model_files.sha256)
"$python" -u "$model/inference.py" --output "$run/shard_0"
"$python" -u "$project/detection/ludongxiao/models/_shared/yolo_coco/aggregate.py" collect "$run" --annotations "$project/dataset/coco2017/annotations/instances_val2017.json"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$project/detection/ludongxiao/models/_shared/yolo_coco/aggregate.py" summarize "$run"
