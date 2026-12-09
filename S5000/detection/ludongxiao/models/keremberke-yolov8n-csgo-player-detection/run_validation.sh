#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/csgo-object-detection/valid"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/csgo_valid_$(date -u +%Y%m%dT%H%M%SZ)"}
export MUSA_VISIBLE_DEVICES="${S5000_GPU:-5}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

printf '%s  %s\n' cbd385d6d3af08e90c8e58f0db92a165709ea394b2fc56e39c1c852d66b4a2ac "$model/weights/best.pt" | sha256sum -c -
printf '%s  %s\n' 9274b6e268526119769a19852be048ba7d24964bf49338f4aab6611836b8575c "$dataset/annotations.json" | sha256sum -c -

"$python" -u "$model/inference.py" "$dataset" "$run" > "$run/inference.log" 2>&1
"$python" -u "$model/score.py" "$dataset" "$run" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
