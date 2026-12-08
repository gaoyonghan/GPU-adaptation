#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/activate
python -B -c 'import torch, torch_npu, torchvision; print(f"torch={torch.__version__}, torch-npu={torch_npu.__version__}, torchvision={torchvision.__version__}, visible NPU={torch.npu.device_count()}"); assert torch.npu.is_available()'
