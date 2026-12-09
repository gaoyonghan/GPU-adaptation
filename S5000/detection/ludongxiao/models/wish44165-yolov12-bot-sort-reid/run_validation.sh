#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
envdir="$HOME/workspace/shared/miniconda3"
musa_env="$envdir/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/ultralytics-8.3.228-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$envdir/lib:/usr/local/musa/lib"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false

run=${1:-"$model/result/track3_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
frames=30337
pids=()
for shard in 0 1 2 3; do
    export YOLO_CONFIG_DIR="$run/.ultralytics/shard_$shard"
    mkdir -p "$YOLO_CONFIG_DIR"
    MUSA_VISIBLE_DEVICES=$((4+shard)) "$python" -u "$model/inference.py" \
        --start "$((frames*shard/4))" --stop "$((frames*(shard+1)/4))" \
        --output "$run/shard_$shard" > "$run/shard_$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi
"$python" -u "$model/score_validation.py" "$run" | tee "$run/evaluation.log"
