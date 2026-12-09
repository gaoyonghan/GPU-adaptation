# Intel/zoedepth-nyu-kitti

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

```bash
cd /data/lijianxu/depth-estimation/zehong/models/Intel--zoedepth-nyu-kitti
```

## 1. 填写路径

在同一个 Bash 会话中执行以下命令。项目整体换挂载时修改 PROJECT_ROOT。数据、权重、共享环境分别挂载时，修改 DATA_ROOT、WEIGHTS 或 ENV_ROOT。CONDA_SH 和 CANN_ENV 按当前容器中的实际安装位置修改。结果默认写入模型的 result/，也可把 RESULT_ROOT 改为其他可写目录。

```bash
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/depth-estimation"
MODEL_DIR="$TASK_DIR/zehong/models/Intel--zoedepth-nyu-kitti"
ENV_DIR="$ENV_ROOT/npu-m03-depth"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源 https://huggingface.co/Intel/zoedepth-nyu-kitti 。weights/ 包含独立 config.json、preprocessor_config.json、model.safetensors；详细范围见 assets.json。requirements.txt为对应共享环境的安装清单。

NYUv2 使用 `dataset/NYUv2/filename_list_test.txt` 列出的 654 张测试图与深度真值。清单每行的前两列是相对 `NYUv2/` 的 RGB 和深度路径，推理入口逐项读取这两列。该模型输出 metric depth，按 NYUv2 有效像素和深度范围直接评分。

## 2. 激活已有共享环境

模型使用 npu-m03-depth。在可见 910B 的容器中直接激活共享环境。

```bash
source "$CONDA_SH" &&
  source "$CANN_ENV" &&
  conda activate "$ENV_DIR"
```

在独立环境中安装依赖的步骤和对应清单见[共享环境说明](../../environment/README.md#3-安装依赖)。

## 3. 推理

下面的命令运行完整评测范围。做单样本检查时，在推理命令末尾添加 --max-samples 1。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --dataset NYUv2 --attention eager \
    --output-root "$RUN_DIR"
```

默认batch=1、workers=4、预热3次、FP32。显式设置ZoeDepth backbone attention为eager并校验实际配置，不允许SDPA；不使用torch.compile。eager约束的是模型注意力实现，不是CPU回退。双端均执行原图和水平翻转两个模型前向，融合后评价；纯前向耗时为两个设备事件时长之和，排除预处理、传输、翻转与融合。指标abs_rel、delta1等由公共evaluate.py离线计算。

## 4. 评分

评分沿用当前 Bash 会话中的 RUN_DIR，读取本次推理保存的预测及数据协议。

```bash
python -B "$TASK_DIR/evaluate.py" --run-dir "$RUN_DIR"
```

## 5. 验收结果

在本次输出目录核对成功、跳过和失败样本数。用同一次全量运行的同一数据集登记以下指标，将 `<数据集>` 替换为实际键名，例如 `NYUv2`。

| 指标 | 结果文件与 JSON 字段 |
| --- | --- |
| AbsRel | `summary.json` → `datasets.<数据集>.metrics.abs_rel` |
| δ1 | `summary.json` → `datasets.<数据集>.metrics.delta1` |
| 平均前向耗时（ms/图） | `inference_summary.json` → `datasets.<数据集>.forward_ms_per_image`。评分后同值见 `summary.json` → `datasets.<数据集>.evaluation.forward_ms_per_image`。 |

## 无 AFS 的 Ascend 910B 深度估计复现

以下命令从本地克隆的 `GPU-adaptation/910b/` 根目录执行。先将 `REPO_ROOT` 改为本地仓库的绝对路径，之后所有命令在同一个 Bash 会话中运行。

```bash
REPO_ROOT="$HOME/GPU-adaptation"
cd "$REPO_ROOT/910b"
MODEL_DIR="$PWD/depth-estimation/zehong/models/Intel--zoedepth-nyu-kitti"
DATASET_ROOT="$PWD/dataset"
ENV_DIR="$PWD/env/npu-m03-depth"
RUN_ROOT="$PWD/results/Intel--zoedepth-nyu-kitti"
```

### 准备 NYUv2 测试数据

本模型只使用 NYUv2 test。通过 NYU Depth V2 官方页面申请并下载同步后的数据包，按页面许可和步骤完成账户或人工下载要求。将其解压整理到 `dataset/NYUv2/`。需要保留 `filename_list_test.txt` 及其中逐行引用的 RGB 和深度文件。官方页面提供数据说明和下载入口 <https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html>。

已有数据时检查 654 行测试清单、每行前两列对应文件均存在，并确认文件清单对应 NYUv2 test。下面命令可验证这些路径。

```bash
python - <<'PY'
from pathlib import Path
root = Path.cwd() / "dataset/NYUv2"
rows = [line.split() for line in (root / "filename_list_test.txt").read_text().splitlines() if line.strip()]
missing = [(row[0], row[1]) for row in rows if not (root / row[0]).is_file() or not (root / row[1]).is_file()]
print(f"samples={len(rows)} missing_pairs={len(missing)}")
if len(rows) != 654 or missing:
    raise SystemExit(1)
PY
```

预期布局如下。`filename_list_test.txt` 中的路径相对于 `dataset/NYUv2/`。

```text
dataset/NYUv2/
├── filename_list_test.txt
├── test/<scene>/rgb_<frame>.png
├── test/<scene>/depth_<frame>.png
├── test/<scene>/filled_<frame>.png
├── train/<scene>/...
├── filename_list_train.txt
├── scene_list_test.txt
└── scene_list_train.txt
```

推理和评分使用 `filename_list_test.txt` 指向的 `test/` RGB 与 `depth_*.png`。训练文件和 `filled_*.png` 不用于本次评测。

### 创建或复用环境

该模型映射到环境 ID `npu-m03-depth`，Python 3.11.16，CANN 8.5.0，Ascend 910B，x86_64。该环境组同时用于本仓库其余深度模型。首次创建环境前安装与设备驱动兼容的 CANN 8.5.0，并在同一个 shell 中加载 CANN。仓库内安装清单位于 `environments/npu-m03-depth/requirements.txt`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3.11 -m venv --copies "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --no-deps -r "$PWD/environments/npu-m03-depth/requirements.txt"
python -m pip check
python -c 'import torch, torch_npu, torchvision; print(torch.__version__, torch_npu.__version__, torchvision.__version__); print("npu_available", torch.npu.is_available(), "count", torch.npu.device_count())'
```

若环境已存在，先激活并运行相同的 `pip check`、导入和 NPU 检查命令。推理需要 `torch.npu.is_available()` 返回 True。清单中的 PyTorch CPU wheel、torchvision 和 torch-npu 需与安装的 CANN 和 x86_64 目标匹配。

### 准备模型权重与辅助资产

模型来源为 `Intel/zoedepth-nyu-kitti`。资产清单未固定上游修订，模型卡上的文件版本可能随上游更新。请打开模型卡的 Files and versions 页面，下载下列文件。权重、配置和处理器文件的路径相对于 `weights/`，名称与大小写必须一致。 [Hugging Face 模型卡](https://huggingface.co/Intel/zoedepth-nyu-kitti)

将下载完成的文件放到本地检出目录 `depth-estimation/zehong/models/Intel--zoedepth-nyu-kitti/weights/`，并保持以下层级。权重文件大小为本机资产清单中的字节数，可用于检查是否下载完整。

```text
config.json  (2339 bytes)
model.safetensors  (1380374404 bytes)
preprocessor_config.json  (765 bytes)
```

已下载的文件可用下面的命令检查大小并计算 SHA256。仅当文件列表和大小与上表相符时继续；若上游版本不同，需核对模型卡和对应修订。

```bash
WEIGHTS="$PWD/depth-estimation/zehong/models/Intel--zoedepth-nyu-kitti/weights"
python - "$WEIGHTS" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = {
    'config.json': 2339,
    'model.safetensors': 1380374404,
    'preprocessor_config.json': 765,
}
problems = []
for relative, size in expected.items():
    file = root / relative
    if not file.is_file():
        problems.append(f"missing: {relative}")
    elif file.stat().st_size != size:
        problems.append(f"size mismatch: {relative}, got {file.stat().st_size}, expected {size}")
if problems:
    raise SystemExit("\n".join(problems))
print(f"Checked {len(expected)} files under {root}")
PY
find "$WEIGHTS" -type f ! -path '*/.cache/*' ! -name README.md -print0 | sort -z | xargs -0 sha256sum
```

### 冒烟、全量推理与评分

先激活环境并加载 CANN。冒烟和全量运行使用互不相同的新结果目录。以下命令均从 `910b/` 根目录执行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
mkdir -p "$RUN_ROOT"
python -B "$MODEL_DIR/inference.py" --weights "$MODEL_DIR/weights" --dataset-root "$DATASET_ROOT" --dataset NYUv2 --attention eager --max-samples 1 --output-root "$RUN_ROOT/smoke"
python -B "$PWD/depth-estimation/evaluate.py" --run-dir "$RUN_ROOT/smoke" --dataset-root "$DATASET_ROOT"
```

冒煙成功后运行 654 张完整 NYUv2 test，并评分。

```bash
python -B "$MODEL_DIR/inference.py" --weights "$MODEL_DIR/weights" --dataset-root "$DATASET_ROOT" --dataset NYUv2 --attention eager --output-root "$RUN_ROOT/full"
python -B "$PWD/depth-estimation/evaluate.py" --run-dir "$RUN_ROOT/full" --dataset-root "$DATASET_ROOT"
```

每次运行需使用尚不存在的输出目录。检查 `inference_output.json` 状态为 `completed`，`inference_summary.json` 和 `NYUv2/inference_records.csv` 均记录 654 张全量样本，预测位于 `NYUv2/raw_predictions/`。评分后检查 `summary.json`、`summary.csv`、`per_image_metrics.csv`，确认成功数为 654 且跳过和失败数为 0。`forward_ms_per_image` 是单图模型前向平均毫秒数，`stage1_dataset_seconds` 是数据集推理耗时，评分耗时记录在 `summary.json`。

2026-12-09 本机现有权重、共享环境与 910B 上完成了单样本冒烟和全量 NYUv2 test 推理评分。全量结果为 AbsRel 0.076526、RMSE 0.275236 m、Log10 0.033074、δ1 0.952769、δ2 0.995619、δ3 0.998993，654/654 张完成，平均纯前向耗时 281.22 ms/图。新机器上的环境安装和权重下载未在本次操作中执行。
