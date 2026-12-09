#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
export PYTHONPATH="$project/detection/ludongxiao/environment/.runtime/transformers-4.51.3-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${1:-"$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
mkdir -p "$run"
read -r -a devices <<< "${S5000_GPUS:-4 5 6 7}"
pids=()
for index in "${!devices[@]}"; do
    MUSA_VISIBLE_DEVICES="${devices[index]}" "$python" -u "$model/inference.py" \
        --output "$run/shard_$index" --shard-index "$index" --shards "${#devices[@]}" \
        >"$run/shard_$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

"$python" -u "$model/aggregate.py" "$run"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run" > "$run/evaluation.log" 2>&1
"$python" - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
result = json.loads((run / "standardized_detection/metrics.json").read_text())
timing = json.loads((run / "run.json").read_text())
scores, scope = result["metrics"], result["scope"]
summary = "\n".join([
    f"{result['model']} | Microsoft COCO 2017 val2017 | MTT S5000 (MUSA)",
    f"Images: {scope['images']} | Categories: {scope['categories']}",
    f"AP: {scores['AP'] * 100:.6f}%",
    f"AP50: {scores['AP50'] * 100:.6f}%",
    f"Mean synchronized model forward: {timing['average_forward_ms_per_image']:.6f} ms/image",
]) + "\n"
(run / "summary.txt").write_text(summary)
print(summary, end="")
PY
