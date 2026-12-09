#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/football-object-detection/valid"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/football_valid_$(date -u +%Y%m%dT%H%M%SZ)"}
export MUSA_VISIBLE_DEVICES="${S5000_GPU:-5}"
export PYTHONPATH="$model/vendor/yolov5:$root/detection/ludongxiao/environment/.runtime/yolov5-v7.0-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLOv5_AUTOINSTALL=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

printf '%s  %s\n' eeb8c9198cbdbdc2c1a4f4287ff42f8b36b97095c84ead5763c153717f6738fe "$model/weights/best.pt" | sha256sum -c -
annotations_sha=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["scoring_annotations_sha256"])' "$dataset/dataset_manifest.json")
printf '%s  %s\n' "$annotations_sha" "$dataset/annotations.json" | sha256sum -c -

"$python" -u "$model/inference.py" "$dataset" "$run" > "$run/inference.log" 2>&1
"$python" -u "$model/score.py" "$dataset" "$run" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
