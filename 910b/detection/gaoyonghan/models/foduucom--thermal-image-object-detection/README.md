# foduucom/thermal-image-object-detection 昇腾 910B 适配

已在 Ascend 910B2C 的 npu:0 完成 FLIR thermal validation 八类评测。冒烟和全量均使用统一 CPU evaluate.py，全量覆盖 1,144 张图像。

## 复用 AFS 资产

```bash
cd /data/lijianxu/detection/gaoyonghan/models/foduucom--thermal-image-object-detection
```

复用带旧版 Ultralytics overlay 的 npu-detection-cann850-py311-torch271，使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。入口加载 overlays/npu-ultralytics8043 中的 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28。映射位于 ../../environment/model_environment.csv。

从模型目录执行：

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

    source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
    source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

    python inference.py --phase smoke --output-root result/run_smoke_002
    python ../../evaluate.py --run-dir "$PWD/result/run_smoke_002"

    python inference.py --phase full --output-root result/run_910b_003
    python ../../evaluate.py --run-dir "$PWD/result/run_910b_003"

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 获取 FLIR ADAS Thermal validation 数据

FLIR ADAS 数据需通过 [Teledyne FLIR 官方申请页面](https://oem.flir.com/en-gb/solutions/automotive/adas-dataset-form/)提交申请并按页面要求获取授权。获批后下载 ADAS 数据集，将验证图像及 COCO 标注整理到 `910b/dataset/flir_adas_thermal_eval/images_thermal_val/`。入口需要 `coco.eval6.json` 和 `data/` 下的 JPG 图像。

```text
910b/dataset/flir_adas_thermal_eval/images_thermal_val/
├── coco.eval6.json
└── data/*.jpg
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-ultralytics8043`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-ultralytics8043/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-ultralytics8043"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-ultralytics8043.txt"
model_requirements="$PWD/detection/gaoyonghan/models/foduucom--thermal-image-object-detection/requirements.txt"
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

公开模型仓库为 [foduucom/thermal-image-object-detection](https://huggingface.co/foduucom/thermal-image-object-detection)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/foduucom--thermal-image-object-detection/weights/foduucom/thermal-image-object-detection/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/foduucom--thermal-image-object-detection/weights/foduucom/thermal-image-object-detection"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' foduucom/thermal-image-object-detection main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/foduucom--thermal-image-object-detection/weights/foduucom/thermal-image-object-detection/
├── best.pt
├── config.json
├── image.jpg
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/foduucom--thermal-image-object-detection"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/foduucom--thermal-image-object-detection/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
- 原生命令参数和所需权重版本以 `inference/entrypoint.json` 及 `provenance/` 记录为准。
