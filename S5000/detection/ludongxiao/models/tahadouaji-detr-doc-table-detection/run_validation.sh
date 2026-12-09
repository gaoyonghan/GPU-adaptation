#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
dataset="$project/dataset/icdar2019_ctdar_tracka_test"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/transformers-4.51.3-timm-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${1:-"$model/result/icdar2019_ctdar_tracka_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
(cd "$model/weights" && sha256sum -c model_files.sha256)
if [ ! -s "$dataset/annotations.json" ]; then
    "$python" -u "$model/prepare_dataset.py" "$dataset"
fi

read -r -a devices <<< "${S5000_GPUS:-5}"
pids=()
for index in "${!devices[@]}"; do
    MUSA_VISIBLE_DEVICES="${devices[index]}" "$python" -u "$model/inference.py" \
        --output "$run/shard_$index" --shard-index "$index" --shards "${#devices[@]}" \
        > "$run/shard_$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

"$python" -u "$model/aggregate.py" collect "$run" --annotations "$dataset/annotations.json"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" -u "$model/aggregate.py" summarize "$run"
