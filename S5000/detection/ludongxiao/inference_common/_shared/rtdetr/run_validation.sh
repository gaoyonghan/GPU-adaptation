#!/usr/bin/env bash
set -euo pipefail

runner="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model=$1
project="$(cd "$model/../../../.." && pwd)"
dataset="$project/dataset/coco2017"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/transformers-4.51.3-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${2:-"$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
weight_hash=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["weight_sha256"])' "$model/weights/source.json")
(cd "$model/weights" && printf '%s  model.safetensors\n' "$weight_hash" | sha256sum -c)
read -r -a devices <<< "${S5000_GPUS:-4 5}"
pids=()
for index in "${!devices[@]}"; do
    MUSA_VISIBLE_DEVICES="${devices[index]}" "$python" -u "$runner/inference.py" \
        --model "$model" --dataset "$dataset" --output "$run/shard_$index" \
        --shard-index "$index" --shards "${#devices[@]}" > "$run/shard_$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

"$python" -u "$runner/aggregate.py" collect "$run" --annotations "$dataset/annotations/instances_val2017.json"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$runner/aggregate.py" summarize "$run"
