#!/usr/bin/env bash
set -euo pipefail

runner="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model=$1
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
runtime="$project/detection/ludongxiao/environment/.runtime"
export PYTHONPATH="$model/.runtime:$runtime/transformers-4.51.3-timm-cpuvision:$runtime/onnx-1.18.0-ort-1.22.1-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${2:-"$model/result/full_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
(cd "$model/weights" && sha256sum -c model_files.sha256)
read -r -a devices <<< "${S5000_GPUS:-5}"
pids=()
for index in "${!devices[@]}"; do
    MUSA_VISIBLE_DEVICES="${devices[index]}" "$python" -u "$runner/inference.py" \
        --model "$model" --output "$run/shard_$index" --shard "$index" --shards "${#devices[@]}" \
        > "$run/shard_$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

"$python" -u "$runner/aggregate.py" collect "$run"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$runner/aggregate.py" summarize "$run"
