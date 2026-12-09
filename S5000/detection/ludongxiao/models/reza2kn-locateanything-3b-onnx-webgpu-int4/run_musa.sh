#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
runtime="$root/detection/ludongxiao/environment/.runtime"
export PYTHONPATH="$runtime/onnx-1.18.0-ort-1.22.1-cpuvision:$runtime/transformers-4.51.3-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

run=${1:-"$model/result/refcoco_unc_val_musa_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
python="$base/bin/python3.10"
pids=()
queries=()
for shard in 0 1 2 3; do
    gpu=$((4 + shard))
    start=$((375 * shard))
    stop=$((start + 375))
    output="$run/shard_$shard"
    MUSA_VISIBLE_DEVICES="$gpu" "$python" -u "$model/inference.py" \
        --backend musa --batch --warmup 1 --start "$start" --stop "$stop" --output "$output" \
        > "$run/shard_$shard.log" 2>&1 &
    pids+=("$!")
    queries+=("$output/queries.jsonl")
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if ((status)); then
    exit "$status"
fi
"$python" -u "$model/evaluate_grounding.py" "$run" "${queries[@]}" | tee "$run/evaluation.log"
