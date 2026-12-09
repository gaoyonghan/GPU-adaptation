#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
dataset="$project/dataset/isfire-4"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/ultralytics-8.4.113-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export YOLO_CONFIG_DIR="$model/.ultralytics" YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-5}"

run=${1:-"$model/result/isfire4_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
annotations=${2:-"$dataset/annotations.json"}
mkdir -p "$run" "$YOLO_CONFIG_DIR"
(cd "$model/weights" && sha256sum -c model_files.sha256)
if [ ! -s "$dataset/annotations.json" ]; then
    "$python" -u "$model/prepare_dataset.py" "$dataset"
fi

"$python" -u "$model/inference.py" --output "$run/shard_0" --annotations "$annotations"
"$python" -u "$model/aggregate.py" collect "$run" --annotations "$annotations"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$model/aggregate.py" summarize "$run"
