# g-astruc-UniverSat

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

### 1. 配置路径

在同一个 Bash 会话中执行以下命令，使用现有路径和共享环境。

```bash
cd /data/lijianxu/image-feature-extraction/zehong/models/g-astruc--UniverSat
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/g-astruc--UniverSat"
ENV_DIR="$ENV_ROOT/npu-m05-feature4"
WEIGHTS="$MODEL_DIR/weights"
BUNDLE="$DATA_ROOT/pastis_spot_bundle_1000"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源为 https://huggingface.co/g-astruc/UniverSat

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/model.safetensors`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/pastis_spot_bundle_1000` |

本模型输出 `encode_spatial_tokens`。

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
test -d "$ROOT/image-feature-extraction/zehong/models/g-astruc--UniverSat"
TASK_DIR="$ROOT/image-feature-extraction"
MODEL_DIR="$TASK_DIR/zehong/models/g-astruc--UniverSat"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$ROOT/env/shared/npu-m05-feature4"
RESULT_ROOT="$MODEL_DIR/result"
BUNDLE="$ROOT/dataset/pastis_spot_bundle_1000"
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

使用 [IGNF/PASTIS-HD](https://huggingface.co/datasets/IGNF/PASTIS-HD) 的 revision `094ef818db3e826ac5ed611cd2ca11106fac7ed3`。项目输入使用 fold 1 的 SPOT 六号三波段影像，每张 1280×1280 影像分成 4×4 个不重叠的 320×320 窗口，再按样本 ID 的 SHA256 升序选前 1,000 个。归一化统计来自 folds 2–5，配置随模型代码交付。

从 `910b/` 根目录下载源数据到 `dataset/PASTIS-HD/`。数据量较大，已有文件可由下载工具复用。

```bash
mkdir -p "$ROOT/dataset"
huggingface-cli download IGNF/PASTIS-HD --repo-type dataset \
  --revision 094ef818db3e826ac5ed611cd2ca11106fac7ed3 \
  --include 'metadata.geojson' 'DATA_SPOT/*' \
  --local-dir "$ROOT/dataset/PASTIS-HD"
```

下面创建输入包。每条清单保存源影像哈希、切片位置及生成文件哈希。输出目录需要尚不存在。

```bash
python - "$ROOT/dataset/PASTIS-HD" "$BUNDLE" \
  "$MODEL_DIR/inference/data_description/normalization.json" <<'PYDATA'
import hashlib
import json
import pathlib
import shutil
import sys

import rasterio
from rasterio.windows import Window

source, output, normalization = map(pathlib.Path, sys.argv[1:])
if output.exists():
    raise SystemExit(f"输出目录已存在: {output}")
metadata = json.loads((source / "metadata.geojson").read_text())
paths = list((source / "DATA_SPOT").rglob("*.tif"))
images = {int(path.stem.rsplit("_", 1)[1]): path for path in paths}
ids = [int(item["properties"]["ID_PATCH"]) for item in metadata["features"]
       if item["properties"]["Fold"] == 1]
missing = set(ids) - images.keys()
if missing:
    raise SystemExit(f"缺少 {len(missing)} 个 fold 1 SPOT 文件")
candidates = [(f"pastis_{patch}_r{row}_c{col}", patch, row, col)
              for patch in ids for row in range(4) for col in range(4)]
candidates.sort(key=lambda item: hashlib.sha256(item[0].encode()).hexdigest())
(output / "images").mkdir(parents=True)
source_hashes = {}
with (output / "input_manifest.jsonl").open("w", encoding="utf-8") as manifest:
    for sample_id, patch, row, col in candidates[:1000]:
        path = images[patch]
        if patch not in source_hashes:
            source_hashes[patch] = hashlib.sha256(path.read_bytes()).hexdigest()
        window = Window(col * 320, row * 320, 320, 320)
        target = output / "images" / f"{sample_id}.tif"
        with rasterio.open(path) as src:
            if (src.width, src.height, src.count) != (1280, 1280, 3):
                raise ValueError(f"SPOT 图像形状不符合要求: {path}")
            profile = src.profile.copy()
            profile.update(width=320, height=320,
                           transform=src.window_transform(window), compress="deflate")
            with rasterio.open(target, "w", **profile) as dst:
                dst.write(src.read(window=window))
        record = {"sample_id": sample_id,
                  "relative_path": target.relative_to(output).as_posix(),
                  "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                  "source_patch_id": patch, "source_fold": 1,
                  "source_sha256": source_hashes[patch],
                  "window_xywh": [col * 320, row * 320, 320, 320]}
        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
shutil.copyfile(normalization, output / "normalization.json")
PYDATA

wc -l "$BUNDLE/input_manifest.jsonl"
```

使用同一份生成的包在两端提取特征。TIFF 文件编码可能随 GDAL 版本不同，原项目清单 SHA256 为 `723018e901fdf0161a1c6079548db9c051d3dd3706741028ccc71a0f05168775`。

### 下载权重和运行资产

模型来源为 [g-astruc/UniverSat](https://huggingface.co/g-astruc/UniverSat)。权重保存到本模型的 `weights/` 目录。本地资产记录的上游 revision 为 `177d1ef81948002d114874deae3884a96fb779cd`。如模型仓库要求登录或授权，请先按模型页面的说明获取访问权限。文件已存在时跳过下载。

```bash
mkdir -p "$WEIGHTS"
if [ -s "$WEIGHTS/model.safetensors" ]; then
  echo "model.safetensors 已存在，跳过下载"
else
  huggingface-cli download 'g-astruc/UniverSat' 'model.safetensors' --revision 177d1ef81948002d114874deae3884a96fb779cd --local-dir "$WEIGHTS"
fi
```

### 冒烟、全量提取和评分

本模型提取 `encode_spatial_tokens`。实际预处理、形状、数据类型和保存协议以输出的 `evaluation_config.json` 和模型实现为准。两端使用同一份权重和输入。每次运行使用新的结果目录。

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
