#!/usr/bin/env bash
set -e
source /usr/local/Ascend/cann/set_env.sh
export PYTHONDONTWRITEBYTECODE=1
python=/data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/python
"$python" -c 'import torch, torch_npu, timm, transformers; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, timm.__version__, transformers.__version__)'
