# YOLOE 昇腾 910B 适配

项目指定的 YOLOE-11s prompt-free 权重已在昇腾 910B2C 的 `npu:0` 上完成 10 张 LVIS minival 图像的冒烟推理与统一评测。

## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2。以下命令从 `detection/gaoyonghan/` 执行。若目录已存在，为推理与评测使用同一个新目录名。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/jameslahm--yoloe
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"

python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_910b
python evaluate.py --run-dir gaoyonghan/models/jameslahm--yoloe/result/run_smoke_910b

python inference.py --phase full --output-root result/run_910b_001
python evaluate.py --run-dir gaoyonghan/models/jameslahm--yoloe/result/run_910b_001
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 准备 LVIS v1.0 YOLOE minival 数据

YOLOE minival 清单及标签映射来自 [THU-MIG/yoloe 官方仓库](https://github.com/THU-MIG/yoloe)，LVIS 标注从 [LVIS 官方数据页](https://www.lvisdataset.org/dataset)获取，COCO val 图像从 [COCO 官方下载页](https://cocodataset.org/#download)获取。将文件放置在 `910b/dataset/yoloe_lvis_minival/`，并复用共享 COCO 归档。

```bash
d="$PWD/dataset/yoloe_lvis_minival"; coco="$PWD/dataset/COCO2017"
mkdir -p "$d" "$coco"
git clone --depth 1 https://github.com/THU-MIG/yoloe.git "$PWD/dataset/yoloe_source"
curl -fL --retry 3 https://s3.amazonaws.com/cocodataset.org/lvis/lvis_v1_val.json.zip -o "$d/lvis_v1_val.json.zip"
curl -fL --retry 3 https://images.cocodataset.org/zips/val2017.zip -o "$coco/val2017.zip"
```

Obtain `minival.txt` and `lvis-labels-segments.zip` from the YOLOE repository's data instructions and place them in `$d`.

```text
910b/dataset/yoloe_lvis_minival/
├── minival.txt
├── lvis_v1_val.json.zip
└── lvis-labels-segments.zip
910b/dataset/COCO2017/val2017.zip
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/jameslahm--yoloe/requirements.txt"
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

公开模型仓库为 [jameslahm/yoloe](https://huggingface.co/jameslahm/yoloe)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/jameslahm--yoloe/weights/jameslahm/yoloe/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/jameslahm--yoloe/weights/jameslahm/yoloe"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' jameslahm/yoloe main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/jameslahm--yoloe/weights/jameslahm/yoloe/
├── figures/comparison.svg
├── figures/logo.png
├── figures/pipeline.svg
├── figures/visualization.svg
├── fusion_result.json
├── mobileclip_blt.pt
├── yoloe-11l-seg-coco-pe.pt
├── yoloe-11l-seg-coco.pt
├── yoloe-11l-seg-pf.pt
├── yoloe-11l-seg.pt
├── yoloe-11m-seg-coco-pe.pt
├── yoloe-11m-seg-coco.pt
├── yoloe-11m-seg-pf.pt
├── yoloe-11m-seg.pt
├── yoloe-11s-seg-coco-pe.pt
├── yoloe-11s-seg-coco.pt
├── yoloe-11s-seg-pf.pt
├── yoloe-11s-seg.pt
├── yoloe-v8l-seg-coco-pe.pt
├── yoloe-v8l-seg-coco.pt
├── yoloe-v8l-seg-pf.pt
├── yoloe-v8l-seg.pt
├── yoloe-v8m-seg-coco-pe.pt
├── yoloe-v8m-seg-coco.pt
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/jameslahm--yoloe"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/jameslahm--yoloe/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
