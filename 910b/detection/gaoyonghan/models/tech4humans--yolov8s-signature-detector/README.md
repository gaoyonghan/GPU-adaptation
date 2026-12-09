# 昇腾 910B 适配


## 复用 AFS 资产

复用 `env/gaoyonghan/detection/npu-detection-cann850-py311-torch271`。验证环境为 Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Ultralytics 8.4.0。离线依赖检查确认所有条目已安装。

在模型目录激活已有环境。CANN 在本机的初始化脚本如下，其他机器可设置 `ASCEND_SET_ENV`。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
```

依赖已经随 `npu-dxx-detectionx` 和 `npu-detection-cann850-py311-torch271` 两个环境目录交付。迁移时可直接复用这两个目录中的已安装依赖。

小样本复现时使用新的结果目录。

```bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_local
python ../../evaluate.py --run-dir "$PWD/result/run_smoke_local"
```

全量评测命令待 419 张测试时执行。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 获取 Signature Detection 测试分片

该 Hugging Face 数据集需要先在 [tech4humans/signature-detection](https://huggingface.co/datasets/tech4humans/signature-detection) 页面申请访问并接受数据条款。获批后使用已登录的 Hugging Face 账号下载 test Parquet 分片。

```bash
d="$PWD/dataset/signature_test"; mkdir -p "$d"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import hf_hub_download; import sys; hf_hub_download(repo_id="tech4humans/signature-detection", repo_type="dataset", filename="full/test-00000-of-00001.parquet", local_dir=sys.argv[1])' "$d"
test -s "$d/full/test-00000-of-00001.parquet"
```

```text
910b/dataset/signature_test/full/test-00000-of-00001.parquet
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector/requirements.txt"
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

公开模型仓库为 [tech4humans/yolov8s-signature-detector](https://huggingface.co/tech4humans/yolov8s-signature-detector)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector/weights/tech4humans/yolov8s-signature-detector/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector/weights/tech4humans/yolov8s-signature-detector"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' tech4humans/yolov8s-signature-detector main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector/weights/tech4humans/yolov8s-signature-detector/
├── .gitignore
├── assets/demo.mp4
├── assets/model_selection.png
├── assets/roboflow_ds.png
├── assets/sweep.png
├── assets/trials.png
├── config.yaml
├── dataset.py
├── handler.py
├── inference.py
├── pytorch/d2847a9818bb5e1d33ed95a5b9f3cf6426f487a6/weight_source.json
├── pytorch/d2847a9818bb5e1d33ed95a5b9f3cf6426f487a6/yolov8s.pt
├── requirements.txt
├── train/F1_curve.png
├── train/PR_curve.png
├── train/P_curve.png
├── train/R_curve.png
├── train/args.yaml
├── train/confusion_matrix.png
├── train/confusion_matrix_normalized.png
├── train/labels.jpg
├── train/labels_correlogram.jpg
├── train/results.csv
├── train/results.png
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/tech4humans--yolov8s-signature-detector/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
