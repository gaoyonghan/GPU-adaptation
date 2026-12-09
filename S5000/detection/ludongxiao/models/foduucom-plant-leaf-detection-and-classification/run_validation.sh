#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
runtime="$project/detection/ludongxiao/environment/.runtime"
run=${1:-"$model/result/plantdoc_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-5}
export PYTHONPATH="$model/.runtime/ultralytics-8.0.43:$runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$model/.config/Ultralytics" MPLCONFIGDIR="$model/.config/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
(cd "$model/weights" && sha256sum -c model_files.sha256)
"$python" -u "$model/inference.py" "$run" "${@:2}"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$model/summarize.py" "$run"
