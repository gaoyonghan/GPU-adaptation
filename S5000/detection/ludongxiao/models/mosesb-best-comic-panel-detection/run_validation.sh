#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/Manga109s_released_2026_05_21"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/manga109s_$(date -u +%Y%m%dT%H%M%SZ)"}
read -r -a devices <<< "${S5000_GPUS:-4 5 6 7}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

test -s "$dataset/dataset_manifest.json"
printf '%s  %s\n' 566e9ff59ec146afb695eb48a8aaae983b43bb72c3a57f63afafe12f3b349af4 "$model/weights/best.pt" | sha256sum -c -
printf '%s  %s\n' 59aaf23d9fa2e455d7c7570319a798f02e575eb2b51e9f830004ea6d4fed3cc0 "$dataset/frames_coco_v2021.12.30.json" | sha256sum -c -

shards=()
pids=()
for index in "${!devices[@]}"; do
    start=$((8519 * index / ${#devices[@]}))
    stop=$((8519 * (index + 1) / ${#devices[@]}))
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
