#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e24/bin/activate
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -B -c 'import torch, torch_npu; assert torch.npu.is_available(); print("npu-e24 ready")'
