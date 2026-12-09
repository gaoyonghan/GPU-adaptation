# facebook--detr-resnet-50 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。按模型的 `requirements.txt` 记录已核验版本，环境映射见 `../../environment/model_environment.csv`。YOLOv13 所需的 py-cpuinfo 和 seaborn 已补装到共享环境。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/facebook--detr-resnet-50
```

数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```

已存在的结果目录会被拒绝覆盖。复跑更换两条命令中的目录名。

后续全量推理评测命令使用独立目录 `run_910b_001`。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 COCO 2017 val 数据集

入口使用 COCO 2017 val2017 的 5,000 张图和 `instances_val2017.json`。所有使用 COCO val 的模型共用 `910b/dataset/COCO2017/`。已有有效 ZIP 会复用，下载中断的 `.part` 文件可删除后重试。

```bash
d="$PWD/dataset/COCO2017"; mkdir -p "$d"
for item in "val2017.zip|https://images.cocodataset.org/zips/val2017.zip" "annotations_trainval2017.zip|https://images.cocodataset.org/annotations/annotations_trainval2017.zip"; do
  file=${item%%|*}; url=${item#*|}
  if [[ ! -s "$d/$file" ]] || ! unzip -tq "$d/$file" >/dev/null; then
    curl -fL --retry 3 "$url" -o "$d/$file.part"
    unzip -tq "$d/$file.part"
    mv "$d/$file.part" "$d/$file"
  fi
done
unzip -Z1 "$d/val2017.zip" | grep -q '^val2017/000000000139.jpg$'
unzip -Z1 "$d/annotations_trainval2017.zip" | grep -q '^annotations/instances_val2017.json$'
```

```text
910b/dataset/COCO2017/{val2017.zip,annotations_trainval2017.zip}
```

### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/facebook--detr-resnet-50/requirements.txt"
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

公开模型仓库为 [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/facebook--detr-resnet-50/weights/facebook/detr-resnet-50/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/facebook--detr-resnet-50/weights/facebook/detr-resnet-50"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' facebook/detr-resnet-50 main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/facebook--detr-resnet-50/weights/facebook/detr-resnet-50/
├── config.json
├── model.safetensors
├── preprocessor_config.json
├── pytorch/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b/config.json
├── pytorch/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b/model.safetensors
├── pytorch/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b/preprocessor_config.json
├── pytorch/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b/weight_source.json
├── pytorch_model.bin
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/facebook--detr-resnet-50"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/facebook--detr-resnet-50/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
