#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
runtime="$project/detection/ludongxiao/environment/.runtime"
run=${1:-"$model/result/sku110k_fixed_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
arguments=("${@:2}")
read -r -a gpus <<< "${S5000_GPUS:-5 6 7}"

export PYTHONPATH="$model/.runtime/ultralytics-8.0.43:$runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export YOLO_CONFIG_DIR="$model/.config/Ultralytics" MPLCONFIGDIR="$model/.config/matplotlib"
mkdir -p "$run" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
(cd "$model/weights" && sha256sum -c model_files.sha256)

# Import once before the GPU workers open the isolated Ultralytics settings.
"$python" -c 'import ultralytics' > "$run/runtime.log" 2>&1
pids=()
for shard in "${!gpus[@]}"; do
    MUSA_VISIBLE_DEVICES="${gpus[shard]}" "$python" -u "$model/inference.py" "$run/shard_$shard" \
        --shard "$shard" --shards "${#gpus[@]}" "${arguments[@]}" > "$run/shard_$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

"$python" -u "$model/aggregate.py" "$run" "${arguments[@]}"
"$python" -u "$model/score_challenge.py" "$run" > "$run/challenge.log" 2>&1 &
challenge=$!
status=0
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1 || status=1
wait "$challenge" || status=1
if ((status)); then exit "$status"; fi
"$python" -u "$model/summarize.py" "$run"
