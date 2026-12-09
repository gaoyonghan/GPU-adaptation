#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$model/../../../.." && pwd)"
conda="$HOME/workspace/shared/miniconda3"
musa_env="$conda/envs/ludongxiao_musa"
python="$musa_env/bin/python3.10"
runtime="$project/detection/ludongxiao/environment/.runtime"
source="$model/source/WildDet3D"
export PYTHONPATH="$model/native:$model/.runtime:$source:$source/third_party/sam3:$source/third_party/lingbot_depth:$model/source/_deps/utils3d:$runtime/transformers-4.51.3-timm-cpuvision"
export LD_LIBRARY_PATH="$musa_env/lib:$conda/lib:/usr/local/musa/lib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false SAM3_COMPILE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONDONTWRITEBYTECODE=1 MIXED_PRECISION=32 BENCH_UNIFIED_SCORING=1
export TORCH_EXTENSIONS_DIR="$model/.torch_extensions"
export PATH="$model/.runtime/bin:$PATH"

run=$1
shift
export M27_RUN_DIR="$run" M27_MAX_IMAGES=0 MPLCONFIGDIR="$run/matplotlib"
"$python" "$model/prepare_data.py" "$project/dataset/wilddet3d_val" "$run" "$@"
cd "$run/workspace"
"$python" -u "$model/native/test_musa.py"
