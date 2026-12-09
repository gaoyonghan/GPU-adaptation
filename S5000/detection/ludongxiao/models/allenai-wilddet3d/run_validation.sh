#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run=${1:-"$model/result/inthe_wild_v3_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
shards=12
read -r -a devices <<< "${S5000_GPUS:-4 5 6 7}"
mkdir -p "$run/.claims"
printf '%s  %s\n' f8b6a9e548f733ba62625a0d2adc4b0f4fdb6007ee11d9927f9c1027010fee57 \
    "$model/weights/wilddet3d_alldata_all_prompt_v1.0.pt" | sha256sum -c

worker() {
    local gpu=$1 index memory
    for ((index=0; index<shards; index++)); do
        if [ -d "$run/.claims/$index" ]; then continue; fi
        while :; do
            if [ -d "$run/.claims/$index" ]; then break; fi
            memory=$(mthreads-gmi --query-gpu=index,memory.used --format=csv,noheader |
                awk -F, -v gpu="$gpu" '$1+0==gpu {print $2+0}')
            if [[ "$memory" =~ ^[0-9]+$ ]] && ((memory < 1024)); then break; fi
            sleep 12
        done
        if mkdir "$run/.claims/$index" 2>/dev/null; then
            echo "MUSA $gpu starts shard $index/$shards"
            MUSA_VISIBLE_DEVICES="$gpu" bash "$model/run_shard.sh" "$run/shard_$index" "$index" "$shards" \
                > "$run/shard_$index.log" 2>&1
            echo "MUSA $gpu finished shard $index/$shards"
        fi
    done
}

pids=()
for gpu in "${devices[@]}"; do
    worker "$gpu" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi
bash "$model/score_validation.sh" "$run" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
