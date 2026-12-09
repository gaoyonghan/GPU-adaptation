#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
source="$model/source/WildDet3D"
run=$1
export PYTHONPATH="$model/native:$model/.runtime:$source:$source/third_party/sam3:$source/third_party/lingbot_depth:$model/source/_deps/utils3d:$project/detection/ludongxiao/environment/.runtime/transformers-4.51.3-timm-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_EXTENSIONS_DIR="$model/.torch_extensions" MAX_JOBS=2
export PATH="$model/.runtime/bin:$PATH"
"$python" -u "$model/score.py" "$project/dataset/wilddet3d_val" "$run"
