# foduucom--stockmarket-future-prediction 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Ultralytics 8.4.0。按 `requirements.txt` 核验了全部实装版本。推理使用本地 YOLOv8 PyTorch 权重和标准算子，模型路径无需 CUDA 编译扩展、ONNX Runtime 或 NVIDIA 依赖包。环境映射见 `../../environment/model_environment.csv`。

从模型目录执行。默认数据集父目录为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/foduucom--stockmarket-future-prediction
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"

python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

复跑应选新的输出目录。已核对冒烟与全量的参数和目录隔离，

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 获取 build_chart v1 测试集

该公开替代数据集由 Roboflow Universe 发布，页面标注许可为 CC BY 4.0。下载地址为 [build_chart v1](https://universe.roboflow.com/-jbfuk/build_chart-cmj6i-vv7sq)。Roboflow 导出需要账号 API key。将 YOLOv8 格式的 v1 导出解压到 `910b/dataset/stock_future_build_chart_candidate/`，并保留 `test/images/`、`test/labels/` 和 `data.yaml`。

```bash
python -m pip install --index-url https://pypi.org/simple roboflow
python - <<'PY'
import os
from roboflow import Roboflow
root = os.path.abspath("dataset/stock_future_build_chart_candidate")
project = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"]).workspace("-jbfuk").project("build_chart-cmj6i-vv7sq")
project.version(1).download("yolov8", location=root)
PY
```

```text
910b/dataset/stock_future_build_chart_candidate/
└── test/{images,labels}/
└── data.yaml
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/foduucom--stockmarket-future-prediction/requirements.txt"
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
if [[ ! -x "$env_dir/bin/python" ]]; then
  python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
  python3.11 -m venv "$env_dir"
fi
source "$env_dir/bin/activate"
python -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu -r "$base_requirements"
python -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu -r "$model_requirements"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
```

### 3. 下载模型权重

公开模型仓库为 [foduucom/stockmarket-future-prediction](https://huggingface.co/foduucom/stockmarket-future-prediction)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/foduucom--stockmarket-future-prediction/weights/foduucom/stockmarket-future-prediction/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/foduucom--stockmarket-future-prediction/weights/foduucom/stockmarket-future-prediction"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' foduucom/stockmarket-future-prediction main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/foduucom--stockmarket-future-prediction/weights/foduucom/stockmarket-future-prediction/
├── _Stockmarket-Future-Prediction.jpeg
├── best.pt
├── config.json
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/foduucom--stockmarket-future-prediction"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/foduucom--stockmarket-future-prediction/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
