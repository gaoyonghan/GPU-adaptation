#!/usr/bin/env bash
set -eo pipefail
native_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="$(cd -- "$native_dir/../.." && pwd)"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/activate
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
case "${1:-}" in
    --describe)
        exec python -B "$native_dir/run_m92_native.py" --output-root "$model_dir/result" --describe
        ;;
    --preflight)
        shift
        exec python -B "$native_dir/run_m92_native.py" --preflight "$@"
        ;;
    *)
        exec python -B "$model_dir/inference.py" "$@"
        ;;
esac
