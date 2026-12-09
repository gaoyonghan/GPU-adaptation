#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/Hand gestures dataset.v7-complete_v2_416x416.coco/valid"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/hand_gestures_v7_valid_$(date -u +%Y%m%dT%H%M%SZ)"}
export MUSA_VISIBLE_DEVICES="${S5000_GPU:-5}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

printf '%s  %s\n' 0970e628812fc58c9d38bc89220218f64eb35640ad6ab7b2c6ccb06b8628fd31 "$model/weights/best.pt" | sha256sum -c -
annotations_sha=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["scoring_annotations_sha256"])' "$dataset/dataset_manifest.json")
printf '%s  %s\n' "$annotations_sha" "$dataset/annotations.json" | sha256sum -c -

"$python" -u "$model/inference.py" "$dataset" "$run" > "$run/inference.log" 2>&1
"$python" -u "$model/score.py" "$dataset" "$run" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
