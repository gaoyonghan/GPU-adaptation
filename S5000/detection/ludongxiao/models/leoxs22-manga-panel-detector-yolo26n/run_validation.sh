#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/Manga109s_released_2026_05_21"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/manga109s_v2026_$(date -u +%Y%m%dT%H%M%SZ)"}
read -r -a devices <<< "${S5000_GPUS:-5 6 7}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/ultralytics-8.4.155-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$run/ultralytics" MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

test -s "$dataset/annotation_manifest_v2026.json"
printf '%s  %s\n' 73e0fb587ea3afe0d17aa9f0c3b1f5a8001b3ecbc3c77091e0730654b0da9146 "$model/weights/manga_panel_detector_fp32.pt" | sha256sum -c -
printf '%s  %s\n' 78d75635dd54fdde343bbfe4d01cf00e14fbdcea66ed867318a14150c15d58e4 "$dataset/frame_text_coco_v2026.json" | sha256sum -c -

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
