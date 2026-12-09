# 昇腾 910B 适配

Unity 提供的 `yolov8n.onnx` 已接入项目推理入口，在昇腾 910B2C 的 `npu:0` 完成 COCO val2017 10 图冒烟和统一 CPU COCO bbox 评测。验证范围为项目指定的 YOLOv8n 权重。

## 复用 AFS 资产

运行复用 `npu-detection-cann850-py311-torch271`，使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu 和 Ultralytics 8.4.0。共享环境无需额外安装运行依赖。构建脚本另用 ONNX 1.23.2 做图校验，已在现成的 ONNX 环境中复用该包。复编译时，在构建 Python 环境中准备该版本，并让 ATC 的 `python3-config` 指向可用的 Python 3.11。本次已编译的 OM 随模型目录提供。

以下命令从 `detection/gaoyonghan/` 执行。已有同名运行目录时，推理和评测传入同一个新的目录名。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/unity--inference-engine-yolo
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"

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
model_requirements="$PWD/detection/gaoyonghan/models/unity--inference-engine-yolo/requirements.txt"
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

公开模型仓库为 [unity/inference-engine-yolo](https://huggingface.co/unity/inference-engine-yolo)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/unity--inference-engine-yolo/weights/unity/inference-engine-yolo/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/unity--inference-engine-yolo/weights/unity/inference-engine-yolo"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' unity/inference-engine-yolo main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/unity--inference-engine-yolo/weights/unity/inference-engine-yolo/
├── Border Texture.png
├── RunYOLO.cs
├── data/classes.txt
├── info.json
├── models/yolo11n.onnx
├── models/yolo11s.onnx
├── models/yolo12n.onnx
├── models/yolo12s.onnx
├── models/yolov8n.ascend910b2.json
├── models/yolov8n.ascend910b2.om
├── models/yolov8n.onnx
├── models/yolov8s.onnx
├── models/yolov9s.onnx
├── models/yolov9t.onnx
├── preview.jpg
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/unity--inference-engine-yolo"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/unity--inference-engine-yolo/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
