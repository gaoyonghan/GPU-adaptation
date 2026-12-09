#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
runtime="$project/detection/ludongxiao/environment/.runtime"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"

export PYTHONPATH="$runtime/ultralytics-8.0.23-cpuvision:$runtime/ultralytics-8.0.21"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-4}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

run=${1:-"$model/result/blood_cell_valid_$(date -u +%Y%m%dT%H%M%S_%NZ)"}
if (($#)); then shift; fi
run="$(realpath -m "$run")"
export YOLO_CONFIG_DIR="$run/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
cat > "$YOLO_CONFIG_DIR/settings.yaml" <<EOF
datasets_dir: "$project/dataset"
weights_dir: "$model/weights"
runs_dir: "$run"
sync: false
uuid: 0
settings_version: 0.0.1
EOF

"$python" -u "$model/inference.py" --output-dir "$run" "$@"
"$python" -u "$project/detection/evaluate.py" --run-dir "$run"
"$python" - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
metrics = json.loads((run / "standardized_detection/metrics.json").read_text())
timing = json.loads((run / "run.json").read_text())
scope = metrics["scope"]
scores = metrics["metrics"]
summary = "\n".join([
    f"{metrics['model']} | Blood Cell Object Detection valid | {timing['gpu_name'] or timing['device']}",
    f"Images: {scope['images']} | Categories: {scope['categories']}",
    f"AP: {scores['AP'] * 100:.6f}%",
    f"AP50: {scores['AP50'] * 100:.6f}%",
    f"Mean synchronized detector forward: {timing['average_forward_ms_per_image']:.6f} ms/image",
]) + "\n"
(run / "summary.txt").write_text(summary)
print(summary, end="")
PY
