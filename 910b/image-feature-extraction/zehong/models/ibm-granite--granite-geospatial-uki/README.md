# granite-geospatial-uki

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

### 1. 配置路径

在同一个 Bash 会话中执行以下命令，使用现有路径和共享环境。

```bash
cd /data/lijianxu/image-feature-extraction/zehong/models/ibm-granite--granite-geospatial-uki
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/ibm-granite--granite-geospatial-uki"
ENV_DIR="$ENV_ROOT/npu-m04-feature5"
WEIGHTS="$MODEL_DIR/weights"
BUNDLE="$DATA_ROOT/granite_biomass_bundle"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源为 https://huggingface.co/ibm-granite/granite-geospatial-uki

在本模型目录准备权重与配置。必要文件包括 `weights/config.yaml`, `weights/granite_geospatial_uki.pt`, `weights/granite_geospatial_uki_flood_detection_v2.ckpt`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/granite_biomass_bundle` |

本模型输出 `uki_segmentation_output`。

默认输入包包含 1,000 个样本。复现时沿用包内清单与原始文件，并把同一份输入包提供给两端。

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
test -d "$ROOT/image-feature-extraction/zehong/models/ibm-granite--granite-geospatial-uki"
TASK_DIR="$ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/ibm-granite--granite-geospatial-uki"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$ROOT/env/shared/npu-m04-feature5"
RESULT_ROOT="$MODEL_DIR/result"
BUNDLE="$ROOT/dataset/granite_biomass_bundle"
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

本项目四个 Granite 模型共用 `granite_biomass_bundle`。IBM 官方示例使用公开的 HLS L30 与 GEDI 合并数据包，其 `all_ecos_datasplit/test_images/` 包含多波段 TIFF 切片。数据包下载地址和原始用途见 [IBM 示例 notebook](https://github.com/ibm-granite/granite-geospatial-biomass/blob/main/notebooks/agb_getting_started.ipynb) 与 [Zenodo 数据记录](https://doi.org/10.5281/zenodo.12356481)。

从 `910b/` 根目录下载并解压。数据量较大，已有数据时可跳过。

```bash
mkdir -p "$ROOT/dataset"
if [ ! -f "$ROOT/dataset/granite-geospatial-biomass-datasets.tar.gz" ]; then
  curl -fL --retry 3 \
    'https://zenodo.org/records/12356481/files/granite-geospatial-biomass-datasets.tar.gz?download=1' \
    -o "$ROOT/dataset/granite-geospatial-biomass-datasets.tar.gz.part" &&
    mv "$ROOT/dataset/granite-geospatial-biomass-datasets.tar.gz.part" \
      "$ROOT/dataset/granite-geospatial-biomass-datasets.tar.gz"
fi
tar -xf "$ROOT/dataset/granite-geospatial-biomass-datasets.tar.gz" -C "$ROOT/dataset"
```

输入包含多波段 TIFF。以下命令按文件内容哈希及相对路径排序，选取 1,000 个文件并保留 TIFF 原始字节，输出目录需要尚不存在。若 test_images 数量不足，可根据实际需要省略数量限制或准备更大的切片集合。

```bash
python - "$ROOT/dataset/granite-geospatial-biomass-datasets/all_ecos_datasplit/test_images" "$BUNDLE" <<'PYDATA'
import hashlib
import json
import pathlib
import shutil
import sys

source, output = map(pathlib.Path, sys.argv[1:])
if output.exists():
    raise SystemExit(f"输出目录已存在: {output}")
files = []
for path in source.rglob("*.tif"):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    files.append((digest, path.relative_to(source).as_posix(), path))
files.sort()
if len(files) < 1000:
    raise SystemExit(f"TIFF 文件不足 1000 个: {len(files)}")
(output / "images").mkdir(parents=True)
with (output / "input_manifest.jsonl").open("w", encoding="utf-8") as manifest:
    for digest, relative, path in files[:1000]:
        sample_id = "img_" + hashlib.sha256((relative + "\n" + digest).encode()).hexdigest()[:32]
        target = output / "images" / f"{sample_id}.image"
        shutil.copyfile(path, target)
        record = {"sample_id": sample_id,
                  "relative_path": target.relative_to(output).as_posix(),
                  "image_sha256": digest, "source_relative_path": relative}
        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
PYDATA
wc -l "$BUNDLE/input_manifest.jsonl"
sha256sum "$BUNDLE/input_manifest.jsonl"
```

原本地项目包的清单 SHA256 为 `4a28e5f6e3af057668b5e66262fb618b95fa0fc857389146fe1a7fd0b6de606d`。官方数据包与本地项目包的逐文件对应关系尚未验证，两端应使用同一份生成的输入包。

### 下载权重和运行资产

模型来源为 [ibm-granite/granite-geospatial-uki](https://huggingface.co/ibm-granite/granite-geospatial-uki)。权重保存到本模型的 `weights/` 目录。本地资产记录的上游 revision 为 `b581ec89ff06224ec99299fd40cb71343584352e`。如模型仓库要求登录或授权，请先按模型页面的说明获取访问权限。文件已存在时跳过下载。

```bash
mkdir -p "$WEIGHTS"
if [ -s "$WEIGHTS/granite_geospatial_uki_flood_detection_v2.ckpt" ]; then
  echo "granite_geospatial_uki_flood_detection_v2.ckpt 已存在，跳过下载"
else
  huggingface-cli download 'ibm-granite/granite-geospatial-uki' 'granite_geospatial_uki_flood_detection_v2.ckpt' --revision b581ec89ff06224ec99299fd40cb71343584352e --local-dir "$WEIGHTS"
fi
```

本地 `weights/` 还包含以下文件。如需保持这些文件的相对路径，可按需下载。

```bash
if [ ! -s "$WEIGHTS/granite_geospatial_uki.pt" ]; then
  huggingface-cli download 'ibm-granite/granite-geospatial-uki' 'granite_geospatial_uki.pt' --revision b581ec89ff06224ec99299fd40cb71343584352e --local-dir "$WEIGHTS"
fi
```

### 冒烟、全量提取和评分

本模型提取 `uki_segmentation_output`。实际预处理、形状、数据类型和保存协议以输出的 `evaluation_config.json` 和模型实现为准。两端使用同一份权重和输入。每次运行使用新的结果目录。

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
