#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../../../.." && pwd -P)"
dataset="$root/dataset/kaggle-car-plate-detection/v1"
conda="$HOME/workspace/shared/miniconda3"
base="$conda/envs/ludongxiao_musa"
python="$base/bin/python3.10"
run=${1:-"$model/result/kaggle_car_plate_all_$(date -u +%Y%m%dT%H%M%SZ)"}
export MUSA_VISIBLE_DEVICES="${S5000_GPU:-5}"
export PYTHONPATH="$root/detection/ludongxiao/environment/.runtime/transformers-4.51.3-cpuvision"
export LD_LIBRARY_PATH="$base/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$run"

printf '%s  %s\n' a604a6581c55a0159341745a866cc4ed2db3f234317af00465609ca942add339 "$model/weights/model.safetensors" | sha256sum -c -
annotations_sha=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["scoring_annotations_sha256"])' "$dataset/dataset_manifest.json")
printf '%s  %s\n' "$annotations_sha" "$dataset/annotations.json" | sha256sum -c -

"$python" -u "$model/inference.py" "$dataset" "$run" > "$run/inference.log" 2>&1
"$python" -u "$model/score.py" "$dataset" "$run" > "$run/evaluation.log" 2>&1
cat "$run/summary.txt"
