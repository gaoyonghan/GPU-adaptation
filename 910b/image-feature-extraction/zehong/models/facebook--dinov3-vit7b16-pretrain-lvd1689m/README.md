# dinov3-vit7b16-pretrain-lvd1689m

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

### 1. 配置路径

在同一个 Bash 会话中执行以下命令，使用现有路径和共享环境。

```bash
cd /data/lijianxu/image-feature-extraction/zehong/models/facebook--dinov3-vit7b16-pretrain-lvd1689m
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/facebook--dinov3-vit7b16-pretrain-lvd1689m"
ENV_DIR="$ENV_ROOT/npu-m04-feature5"
WEIGHTS="$MODEL_DIR/weights"
BUNDLE="$DATA_ROOT/imagenet_1k_feature_bundle_1000"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源为 https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/model-00001-of-00006.safetensors`, `weights/model-00002-of-00006.safetensors`, `weights/model-00003-of-00006.safetensors`, `weights/model-00004-of-00006.safetensors`, `weights/model-00005-of-00006.safetensors`, `weights/model-00006-of-00006.safetensors`, `weights/model.safetensors.index.json`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |

本模型输出 `pooler_output`。

默认包从 ImageNet-1K 验证集每类取一张，用 1,000 张图覆盖全部类别并控制输出和传输量。双端复现使用同一份输入包。

### 激活已有共享环境

模型使用 npu-m04-feature5。在可见 910B 的容器中直接激活共享环境。

```bash
source "$CONDA_SH" &&
  source "$CANN_ENV" &&
  conda activate "$ENV_DIR"
```

在独立环境中安装依赖的步骤和对应清单见[共享环境说明](../../environment/README.md#3-安装依赖)。

### 冒烟推理

```bash
mkdir -p "$RESULT_ROOT"
SMOKE_BASE="$(mktemp -d "$RESULT_ROOT/smoke_XXXXXX")"
python -B inference.py --weights "$WEIGHTS" --bundle "$BUNDLE" --max-samples 1 --output-root "$SMOKE_BASE/inference"
cat "$SMOKE_BASE/inference/summary.json"
```

### 全量特征提取

下面的命令运行完整评测范围。做单样本检查时，在推理命令末尾添加 --max-samples 1。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --bundle "$BUNDLE" \
    --output-root "$RUN_DIR"
```

### 评分

跨设备评分需要两份独立生成的特征结果，使用相同权重、样本和特征输出定义。A100 结果放在第一个位置，本次 910B 的 RUN_DIR 放在第二个位置。将 A100 的完整结果复制到模型 result/a100_baseline/inference。有 inference/ 子目录时，路径填到直接包含 summary.json、evaluation_config.json、input_manifest.jsonl、feature_index.jsonl 和 features/ 的那一层。

评分器按样本 ID 配对。原示例的 --strict-inputs 保留，用于核对有效预处理配置。

```bash
BASELINE_RUN="$RESULT_ROOT/a100_baseline/inference"
python -B "$TASK_DIR/evaluate.py" "$BASELINE_RUN" "$RUN_DIR" \
  --strict-inputs --output-root "$RUN_BASE/comparison"
```

### 自比快速检查

只有 910B 结果时，可以把第 3 节生成的 RUN_DIR 同时作为两项输入，检查评分流程。报告位于本次运行的 comparison_self_check/comparison_summary.json。正式跨设备评分按上方示例提供 A100 结果。

```bash
python -B "$TASK_DIR/evaluate.py" "$RUN_DIR" "$RUN_DIR" \
  --strict-inputs --output-root "$RUN_BASE/comparison_self_check"
```

### 验收结果

跨设备报告位于本次运行的 comparison/comparison_summary.json。

在比较目录的 `comparison_summary.json` 中核对 `matched_images` 等于本次预期样本数，`invalid_images` 为 0。`status: measured` 表示评分完成。若使用 `--min-cosine`，按项目约定查看阈值判定。

| 登记项 | 结果文件和字段 |
| --- | --- |
| 余弦相似度 | 比较目录的 `comparison_summary.json` → `metrics.cosine.mean` |
| L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.l2_error.mean` |
| 相对 L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.relative_l2.mean` |
| 平均前向耗时（ms/图） | 两端各自运行目录的 `summary.json` → `performance.forward_mean_ms_per_image` |

## 无 AFS 的 Ascend 910B 特征提取复现

以下命令均从本地检出的仓库 `910b/` 根目录执行，并在同一个 Bash 会话中执行。先在终端进入本地仓库的 `910b/` 目录，例如从检出的仓库根目录执行 `cd 910b`。

```bash
ROOT="$PWD"
test -d "$ROOT/image-feature-extraction/zehong/models/facebook--dinov3-vit7b16-pretrain-lvd1689m"
TASK_DIR="$ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/facebook--dinov3-vit7b16-pretrain-lvd1689m"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$ROOT/env/shared/npu-m04-feature5"
RESULT_ROOT="$MODEL_DIR/result"
BUNDLE="$ROOT/dataset/imagenet_1k_feature_bundle_1000"
```

### 创建或激活共享环境

环境 ID 为 `npu-m04-feature5`，Python 3.10.22，CANN 8.5.0，设备为 Ascend 910B。相同环境 ID 的模型共用该环境。CPU 架构通过 `uname -m` 检查，安装与本机架构及 CANN 兼容的 Python、驱动和 wheel。映射中同组模型见 [model_environment.csv](../../environment/model_environment.csv)。

首次安装前，准备 Python 3.10.22 和 CANN，然后执行。

```bash
uname -m
python3.10 --version
mkdir -p "$ROOT/env/shared"
test ! -e "$ENV_DIR"
python3.10 -m venv "$ENV_DIR"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/image-feature-extraction/zehong/environment/shared/npu-m04-feature5/requirements-install.txt"
python -m pip check
```

复用已有环境时执行以下检查。映射指定 torch 2.6.0 和 torch-npu 2.6.0.post5。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
python --version
python -m pip check
python -c 'import platform, torch, torch_npu, torchvision, transformers; print(platform.machine(), torch.__version__, torch_npu.__version__, torchvision.__version__, transformers.__version__); print("NPU available:", torch.npu.is_available())'
```

安装清单由既有环境生成，干净安装和目标架构 wheel 的可用性尚需验证。

### 准备输入数据

原输入包使用 ImageNet-1K validation，每类一张，共 1,000 张，来源版本 `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`。取得 ImageNet validation 图像并解压至 `910b/dataset/imagenet_validation_images/`。也可在完成数据集授权和 Hugging Face 登录后执行 `huggingface-cli download ILSVRC/imagenet-1k --repo-type dataset --revision 49e2ee26f3810fb5a7536bbf732a7b07389a47b5 --include "data/validation-*" --local-dir "$ROOT/dataset/imagenet_source"`，将 Parquet 中的图像解码至上述图像目录。数据访问条件见 [ImageNet](https://www.image-net.org/)。

下载 Parquet 后可用以下命令写出原始图像字节，供抽样脚本读取。

```bash
python - "$ROOT/dataset/imagenet_source/data" "$ROOT/dataset/imagenet_validation_images" <<'PYDATA'
from pathlib import Path
import sys
import pyarrow.parquet as pq

source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
files = sorted(source.glob("validation-*.parquet"))
if not files:
    raise SystemExit("未找到 validation Parquet 文件")
for path in files:
    for index, image in enumerate(pq.read_table(path, columns=["image"]).column("image").to_pylist()):
        (output / f"{path.stem}_{index:06d}.jpg").write_bytes(image["bytes"])
PYDATA
```

以下命令按文件哈希排序选 1,000 张，生成另一份共享输入包。若已存在同名包，先检查清单及图像并复用，生成脚本要求输出目录尚不存在。该抽样不按类别均衡。若需原有逐类包，应取得原包，其清单 SHA256 为 `0bb6256649fa206dcb5608112f025b21c62a8d8c515fe9b627968a5bceb41db5`。

```bash
BUNDLE="$ROOT/dataset/imagenet_shared_1000"
python "$TASK_DIR/zehong/models/apple--aimv2-3B-patch14-448/prepare_inputs.py" \
  --source "$ROOT/dataset/imagenet_validation_images" --output "$BUNDLE" --count 1000
wc -l "$BUNDLE/input_manifest.jsonl"
sha256sum "$BUNDLE/input_manifest.jsonl"
```

该包可供使用同一输入协议的模型复用。复用时检查清单和图像完整性，并将同一份包用于两端。

### 下载权重和运行资产

模型来源为 [facebook/dinov3-vit7b16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m)。权重保存到本模型的 `weights/` 目录。本地资产未记录上游 revision，下载使用当前默认版本。该模型仓库需要先在模型页面申请并获得访问权限，再执行 `huggingface-cli login` 登录已获授权的账号。文件已存在时跳过下载。

```bash
mkdir -p "$WEIGHTS"
if [ -s "$WEIGHTS/model-00001-of-00006.safetensors" ]; then
  echo "model-00001-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00001-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00002-of-00006.safetensors" ]; then
  echo "model-00002-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00002-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00003-of-00006.safetensors" ]; then
  echo "model-00003-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00003-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00004-of-00006.safetensors" ]; then
  echo "model-00004-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00004-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00005-of-00006.safetensors" ]; then
  echo "model-00005-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00005-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00006-of-00006.safetensors" ]; then
  echo "model-00006-of-00006.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'facebook/dinov3-vit7b16-pretrain-lvd1689m' 'model-00006-of-00006.safetensors' --local-dir "$WEIGHTS"
fi
```

### 冒烟、全量提取和评分

本模型提取 `pooler_output`。实际预处理、形状、数据类型和保存协议以输出的 `evaluation_config.json` 和模型实现为准。两端使用同一份权重和输入。每次运行使用新的结果目录。

```bash
mkdir -p "$RESULT_ROOT"
SMOKE_BASE="$(mktemp -d "$RESULT_ROOT/smoke_XXXXXX")"
python -B "$MODEL_DIR/inference.py" --weights "$WEIGHTS" --bundle "$BUNDLE" --max-samples 1 --output-root "$SMOKE_BASE/inference"
cat "$SMOKE_BASE/inference/summary.json"

RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")"
RUN_DIR="$RUN_BASE/inference"
python -B "$MODEL_DIR/inference.py" --weights "$WEIGHTS" --bundle "$BUNDLE" --output-root "$RUN_DIR"
cat "$RUN_DIR/summary.json"
```

保留完整输出目录，包括 `summary.json`、`evaluation_config.json`、`input_manifest.jsonl`、`feature_index.jsonl`、`features/` 和模型生成的其他文件。将 A100 完整输出放入 `result/a100_baseline/inference/`，使用相同样本 ID、权重和预处理协议。

```bash
BASELINE_RUN="$RESULT_ROOT/a100_baseline/inference"
python -B "$TASK_DIR/evaluate.py" "$BASELINE_RUN" "$RUN_DIR" --strict-inputs --output-root "$RUN_BASE/comparison"
cat "$RUN_BASE/comparison/comparison_summary.json"
```

评分器离线比较配对特征。检查 `matched_images`、`invalid_images`、`status`、`metrics.cosine.mean`、`metrics.l2_error.mean` 和 `metrics.relative_l2.mean`，并在各自 `summary.json` 中查看 `performance.forward_mean_ms_per_image`。缺少 A100 结果时，可使用同一结果目录作自比检查评分流程。样本不匹配、无效特征或输入协议不一致时先检查清单及配置。特征一致性报告不计算论文下游任务精度。
