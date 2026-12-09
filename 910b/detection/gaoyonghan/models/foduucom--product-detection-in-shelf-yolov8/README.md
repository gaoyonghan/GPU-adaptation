# foduucom/product-detection-in-shelf-yolov8 昇腾 910B 适配

已在 Ascend 910B2C 的 `npu:0` 上验证 SKU110K_fixed 公开测试集。历史冒烟运行 `result/run_smoke` 覆盖 10 张图。修复 NMS 后，2026-12-05 的全量运行 `result/run_910b_002` 完成 2,936 张图的推理和统一 CPU 评测。

## 复用 AFS 资产

```bash
cd /data/lijianxu/detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8
```

复用 `npu-detection-cann850-py311-torch271`，使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。模型入口自动加载共享环境的 `overlays/npu-ultralytics8043`，其中安装了 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28。自定义安装位置可通过 `LEGACY_ULTRALYTICS_ROOT` 指定。[模型依赖](requirements.txt) · [共享环境清单](../../environment/npu-detection-ultralytics8043.txt) · [模型映射](../../environment/model_environment.csv)

模型默认从 `weights/foduucom/product-detection-in-shelf-yolov8/best.pt` 加载权重，并读取 `../../../../dataset/prepared/sku110k_test/` 下的图像和 `annotations_test.csv`。数据目录另有部署位置时，将 `MODEL_DATASET_ROOT` 指向包含 `prepared/` 的数据集父目录。

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 获取 SKU-110K test 数据

SKU-110K 作者在 [官方项目仓库](https://github.com/eg4000/SKU110K_CVPR19)提供 fixed test 下载入口及获取条件。按该页面要求完成数据申请或条款确认后，下载 fixed test 图像与 `annotations_test.csv`，保存为 `910b/dataset/sku110k_test/SKU110K_fixed.tar.gz`。该归档需包含入口使用的测试图像和 CSV 标注。

```text
910b/dataset/sku110k_test/SKU110K_fixed.tar.gz
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-ultralytics8043`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-ultralytics8043/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-ultralytics8043"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-ultralytics8043.txt"
model_requirements="$PWD/detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/requirements.txt"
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

公开模型仓库为 [foduucom/product-detection-in-shelf-yolov8](https://huggingface.co/foduucom/product-detection-in-shelf-yolov8)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/weights/foduucom/product-detection-in-shelf-yolov8/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/weights/foduucom/product-detection-in-shelf-yolov8"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' foduucom/product-detection-in-shelf-yolov8 main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/weights/foduucom/product-detection-in-shelf-yolov8/
├── best.pt
├── config.json
├── thumbnail.jpg
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
