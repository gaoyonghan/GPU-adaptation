# foduucom--plant-leaf-detection-and-classification 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。程序在导入前将同级 `npu-ultralytics8043` 放到模块搜索路径首位。该目录包含 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28，可通过 `LEGACY_ULTRALYTICS_ROOT` 指向其他安装位置。

在本模型目录执行以下命令。复跑时为冒烟指定新的空路径，已有 `result/run_smoke` 保留本次结果。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```

全量使用下列独立目录。237 图的

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 PlantDoc Object Detection 测试数据

PlantDoc Object Detection 可从数据集公开仓库下载，不需要注册账号。下载仓库归档并解压到 `910b/dataset/plantdoc_object_detection_test/`，保留归档中的 `images/` 和标注文件。

```bash
d="$PWD/dataset/plantdoc_object_detection_test"; mkdir -p "$d"
curl -fL --retry 3 https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/archive/refs/heads/master.zip -o "$d/PlantDoc-Object-Detection-Dataset-master.zip.part"
mv "$d/PlantDoc-Object-Detection-Dataset-master.zip.part" "$d/PlantDoc-Object-Detection-Dataset-master.zip"
unzip -oq "$d/PlantDoc-Object-Detection-Dataset-master.zip" -d "$d"
```

```text
910b/dataset/plantdoc_object_detection_test/
├── PlantDoc-Object-Detection-Dataset-master.zip
└── PlantDoc-Object-Detection-Dataset-master/   # 仓库解压内容，包含图像和标注
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-ultralytics8043`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-ultralytics8043/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-ultralytics8043"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-ultralytics8043.txt"
model_requirements="$PWD/detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/requirements.txt"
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

该模型还映射到依赖层 `npu-ultralytics8043`。模型 `requirements.txt` 通过公开 PyPI 和 PyTorch CPU wheel 源安装专用依赖，入口按映射加载依赖层。

### 3. 下载模型权重

公开模型仓库为 [foduucom/plant-leaf-detection-and-classification](https://huggingface.co/foduucom/plant-leaf-detection-and-classification)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/weights/foduucom/plant-leaf-detection-and-classification/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/weights/foduucom/plant-leaf-detection-and-classification"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' foduucom/plant-leaf-detection-and-classification main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/weights/foduucom/plant-leaf-detection-and-classification/
├── best.pt
├── config.json
├── thumbnail.jpg
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
