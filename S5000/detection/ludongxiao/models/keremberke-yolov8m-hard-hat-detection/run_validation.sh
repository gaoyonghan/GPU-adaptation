#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/hard-hat-detection/valid"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/hard_hat_workers_valid_$(date -u +%Y%m%dT%H%M%SZ)"}
read -r -a devices <<< "${S5000_GPUS:-5}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

test -s "$dataset/dataset_manifest.json"
printf '%s  %s\n' 172a5caea746996f7489aae125ae71c7bddf1c4e8c6ca525badece0feaa5fae1 "$model/weights/best.pt" | sha256sum -c -
printf '%s  %s\n' 3813e6cec240362fa5a098a98cb67b16be2d496dbf37685962c0d64c25f80896 "$dataset/coco_scoring_annotations.json" | sha256sum -c -

shards=()
pids=()
for index in "${!devices[@]}"; do
    start=$((3962 * index / ${#devices[@]}))
    stop=$((3962 * (index + 1) / ${#devices[@]}))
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
