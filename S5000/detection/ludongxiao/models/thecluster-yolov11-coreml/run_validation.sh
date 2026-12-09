#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/coco2017"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%SZ)"}
read -r -a devices <<< "${S5000_GPUS:-5 6 7}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.4.155-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

weight_sha=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["converted_sha256"])' "$model/weights/yolo11n_from_coreml.json")
printf '%s  %s\n' "$weight_sha" "$model/weights/yolo11n_from_coreml.torchscript" | sha256sum -c -
images=5000
shards=()
pids=()
for index in "${!devices[@]}"; do
    start=$((images * index / ${#devices[@]}))
    stop=$((images * (index + 1) / ${#devices[@]}))
    output="$run/shard_$index"
    shards+=("$output")
    MUSA_VISIBLE_DEVICES="${devices[index]}" "$python" -u "$model/inference.py" "$dataset" "$output" \
        --start "$start" --stop "$stop" > "$run/shard_$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if ((status)); then exit "$status"; fi
"$python" -u "$model/score.py" "$dataset" "$run" "${shards[@]}" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
