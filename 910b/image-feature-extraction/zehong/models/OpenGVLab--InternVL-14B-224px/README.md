# InternVL-14B-224px

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

### 1. 配置路径

在同一个 Bash 会话中执行以下命令，使用现有路径和共享环境。

```bash
cd /data/lijianxu/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/OpenGVLab--InternVL-14B-224px"
ENV_DIR="$ENV_ROOT/npu-m05-feature4"
WEIGHTS="$MODEL_DIR/weights"
BUNDLE="$DATA_ROOT/coco_val_bundle_1000"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源为 https://huggingface.co/OpenGVLab/InternVL-14B-224px

在本模型目录准备权重与配置。必要文件包括 `weights/__init__.py`, `weights/config.json`, `weights/configuration_intern_vit.py`, `weights/configuration_internvl.py`, `weights/flash_attention.py`, `weights/model-00001-of-00003.safetensors`, `weights/model-00002-of-00003.safetensors`, `weights/model-00003-of-00003.safetensors`, `weights/model.safetensors.index.json`, `weights/modeling_intern_vit.py`, `weights/modeling_internvl.py`, `weights/modeling_qllama.py`, `weights/preprocessor_config.json`, `weights/pytorch_model-00003-of-00003.bin`, `weights/pytorch_model.bin.index.json`, `weights/special_tokens_map.json`，其余文件见 assets.json。
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/coco_val_bundle_1000` |

本模型输出 `last_hidden_state`。

默认输入包包含 1,000 个样本。复现时沿用包内清单与原始文件，并把同一份输入包提供给两端。

### 激活已有共享环境

模型使用 npu-m05-feature4。在可见 910B 的容器中直接激活共享环境。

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
test -d "$ROOT/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px"
TASK_DIR="$ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/OpenGVLab--InternVL-14B-224px"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$ROOT/env/shared/npu-m05-feature4"
RESULT_ROOT="$MODEL_DIR/result"
BUNDLE="$ROOT/dataset/coco_val_bundle_1000"
```

### 创建或激活共享环境

环境 ID 为 `npu-m05-feature4`，Python 3.11.16，CANN 8.5.0，设备为 Ascend 910B。相同环境 ID 的模型共用该环境。CPU 架构通过 `uname -m` 检查，安装与本机架构及 CANN 兼容的 Python、驱动和 wheel。映射中同组模型见 [model_environment.csv](../../environment/model_environment.csv)。

首次安装前，准备 Python 3.11.16 和 CANN，然后执行。

```bash
uname -m
python3.11 --version
mkdir -p "$ROOT/env/shared"
test ! -e "$ENV_DIR"
python3.11 -m venv "$ENV_DIR"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/image-feature-extraction/zehong/environment/shared/npu-m05-feature4/requirements-install.txt"
python -m pip check
```

复用已有环境时执行以下检查。映射指定 torch 2.7.1 和 torch-npu 2.7.1.post2。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
python --version
python -m pip check
python -c 'import platform, torch, torch_npu, torchvision, transformers; print(platform.machine(), torch.__version__, torch_npu.__version__, torchvision.__version__, transformers.__version__); print("NPU available:", torch.npu.is_available())'
```

安装清单由既有环境生成，干净安装和目标架构 wheel 的可用性尚需验证。

### 准备输入数据

从 [COCO 2017 validation 图像](https://cocodataset.org/#download) 下载数据，按数据提供方的许可、注册或授权要求获取并解压。将待抽样的文件放入 `910b/dataset/coco_val2017/`。 使用共享的图片脚本递归读取图像，按文件内容 SHA256 和相对路径排序选取样本。

COCO validation 图像可直接下载并解压。

```bash
mkdir -p "$ROOT/dataset"
curl -fL --retry 3 https://images.cocodataset.org/zips/val2017.zip -o "$ROOT/dataset/coco_val2017.zip.part" && mv "$ROOT/dataset/coco_val2017.zip.part" "$ROOT/dataset/coco_val2017.zip"
unzip "$ROOT/dataset/coco_val2017.zip" -d "$ROOT/dataset"
mv "$ROOT/dataset/val2017" "$ROOT/dataset/coco_val2017"
```

输出目录必须尚不存在，且位于源目录之外。`--count 1000` 生成 1000 个样本，需确保源目录有足够的有效文件。

```bash
python "$TASK_DIR/zehong/models/apple--aimv2-3B-patch14-448/prepare_inputs.py" \
  --source "$ROOT/dataset/coco_val2017" \
  --output "$BUNDLE" --count 1000
wc -l "$BUNDLE/input_manifest.jsonl"
sha256sum "$BUNDLE/input_manifest.jsonl"
```

该脚本生成 `input_manifest.jsonl` 和复制后的原始文件。两端使用同一份完整输出包。生成样本取决于源文件及其相对路径，原项目包的清单 SHA256 为 `f71ac5867a0329d1ac795dc0e7cc78cc3a4f6ee925146a3bde36093a9813d622`，可据此核对是否与原包一致。已有同一输入包时，核对清单与文件后可复用。

### 下载权重和运行资产

模型来源为 [OpenGVLab/InternVL-14B-224px](https://huggingface.co/OpenGVLab/InternVL-14B-224px)。权重保存到本模型的 `weights/` 目录。本地资产记录的上游 revision 为 `c72300cb8a7ffa62130b54c3deed814acc9d2a61`。如模型仓库要求登录或授权，请先按模型页面的说明获取访问权限。文件已存在时跳过下载。

```bash
mkdir -p "$WEIGHTS"
if [ -s "$WEIGHTS/model-00001-of-00003.safetensors" ]; then
  echo "model-00001-of-00003.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'OpenGVLab/InternVL-14B-224px' 'model-00001-of-00003.safetensors' --revision c72300cb8a7ffa62130b54c3deed814acc9d2a61 --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00002-of-00003.safetensors" ]; then
  echo "model-00002-of-00003.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'OpenGVLab/InternVL-14B-224px' 'model-00002-of-00003.safetensors' --revision c72300cb8a7ffa62130b54c3deed814acc9d2a61 --local-dir "$WEIGHTS"
fi
if [ -s "$WEIGHTS/model-00003-of-00003.safetensors" ]; then
  echo "model-00003-of-00003.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'OpenGVLab/InternVL-14B-224px' 'model-00003-of-00003.safetensors' --revision c72300cb8a7ffa62130b54c3deed814acc9d2a61 --local-dir "$WEIGHTS"
fi
```

本地 `weights/` 还包含以下文件。如需保持这些文件的相对路径，可按需下载。

```bash
if [ ! -s "$WEIGHTS/pytorch_model-00003-of-00003.bin" ]; then
  huggingface-cli download 'OpenGVLab/InternVL-14B-224px' 'pytorch_model-00003-of-00003.bin' --revision c72300cb8a7ffa62130b54c3deed814acc9d2a61 --local-dir "$WEIGHTS"
fi
```

### 冒烟、全量提取和评分

本模型提取 `last_hidden_state`。实际预处理、形状、数据类型和保存协议以输出的 `evaluation_config.json` 和模型实现为准。两端使用同一份权重和输入。每次运行使用新的结果目录。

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
