#!/usr/bin/env bash
# Source this file after selecting the task's Python environment.
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
unset PYTHONPATH
export TF_USE_LEGACY_KERAS=1
export TF_CPP_MIN_LOG_LEVEL=2
task_cache_root="${MODEL_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/gpu-adaptation/classification-eval}"
export HF_HOME="${HF_HOME:-$task_cache_root/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$task_cache_root/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HUB_CACHE}"
export TORCH_HOME="${TORCH_HOME:-$task_cache_root/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$task_cache_root/matplotlib}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$task_cache_root/ultralytics}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$task_cache_root/numba}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$task_cache_root/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$task_cache_root/inductor}"
tf_cudnn8_lib="${TF_CUDNN8_LIB:-${VIRTUAL_ENV:-}/tf-cudnn8/nvidia/cudnn/lib}"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$HF_DATASETS_CACHE" \
  "$TORCH_HOME" "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR" "$NUMBA_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
if [ -d "$tf_cudnn8_lib" ]; then
  export LD_LIBRARY_PATH="$tf_cudnn8_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset tf_cudnn8_lib
unset task_cache_root
