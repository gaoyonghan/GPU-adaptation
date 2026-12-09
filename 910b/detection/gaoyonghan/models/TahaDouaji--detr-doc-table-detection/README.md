# 昇腾 910B 冒烟复测


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu 和 torch-npu 2.7.1.post2。
从模型目录激活。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
```

冒烟用新结果目录。运行路径保持既有 `inference.py`、`weights/`、`result/` 结构。

```bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_local
python ../../evaluate.py --run-dir "$PWD/result/run_smoke_local"
```

全量命令直接运行完整测试集。已清除 `inference/entrypoint.json` 中会在全量前自动执行冒烟的配置。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 ICDAR 2019 cTDaR Track A 测试集

ICDAR 2019 cTDaR Track A 官方测试集（439 张图像）可从 [Zenodo 记录 2649217](https://zenodo.org/records/2649217) 公开下载，无需注册。保存并解压 `TRACKA_test.zip` 到 `910b/dataset/icdar2019_ctdar_tracka_test/`，保留官方图像和 XML 标注文件名。

```bash
d="$PWD/dataset/icdar2019_ctdar_tracka_test"; mkdir -p "$d"
curl -fL --retry 3 https://zenodo.org/api/records/2649217/files/TRACKA_test.zip/content -o "$d/TRACKA_test.zip.part"
mv "$d/TRACKA_test.zip.part" "$d/TRACKA_test.zip"
unzip -oq "$d/TRACKA_test.zip" -d "$d"
```

```text
910b/dataset/icdar2019_ctdar_tracka_test/
├── TRACKA_test.zip
└── 官方解压目录/图像文件及对应 XML 标注
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection/requirements.txt"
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

公开模型仓库为 [TahaDouaji/detr-doc-table-detection](https://huggingface.co/TahaDouaji/detr-doc-table-detection)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection/weights/TahaDouaji/detr-doc-table-detection/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection/weights/TahaDouaji/detr-doc-table-detection"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' TahaDouaji/detr-doc-table-detection main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection/weights/TahaDouaji/detr-doc-table-detection/
├── config.json
├── model.safetensors
├── onnx/config.json
├── onnx/model.onnx
├── onnx/preprocessor_config.json
├── preprocessor_config.json
├── pytorch_model.bin
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/TahaDouaji--detr-doc-table-detection/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。
