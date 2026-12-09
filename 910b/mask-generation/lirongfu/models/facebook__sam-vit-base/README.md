# facebook__sam-vit-base 昇腾 910B 推理适配

在 Ascend 910B 的 `npu:0` 完成 SAM 模型推理及统一 CPU 掩码评测。评测使用 COCO 2017 图像上的 LVIS v1 val 标注，覆盖 19,809 张图像中的 244,645 个有效实例，每个实例使用真值内部单点提示。服务器 2026-12-08 的全量运行记录状态为 `passed`，评分结果为 mIoU 0.5716132881。指标按实例提示协议计算，详见[数据与评分协议](../../docs/datasets-910b.md)。

## 复用 AFS 资产

复用 `mask-pytorch-npu` 环境，现场记录为 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2、Transformers 4.51.3。环境映射见 [model_environment.csv](../../environment/model_environment.csv)，迁移说明和依赖状态见[环境说明](../../environment/README.md)。

从模型目录运行。

```bash
cd /data/lijianxu/mask-generation/lirongfu/models/facebook__sam-vit-base
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
MODEL="facebook__sam-vit-base"
MODEL_DIR="$PROJECT_ROOT/mask-generation/lirongfu/models/$MODEL"
ENV_DIR="$PROJECT_ROOT/env/mask-generation/mask-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
export MASK_DATASET_ROOT="$PROJECT_ROOT/dataset"
RESULT_ROOT="$MODEL_DIR/result"
```

权重包读取 `$MODEL_DIR/weights/best_model.pth`，数据读取 `$MASK_DATASET_ROOT/COCO-2017/`。整体迁移已有环境时，保留 `env/shared/npu-m05-feature4` 和 `env/mask-generation/mask-pytorch-npu` 的相对布局。

```bash
source "$CANN_ENV" && source "$ENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
npu-smi info
python -B -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

以下命令运行 2 个实例点提示，并自动评分。每次使用新的结果根目录，运行器会在其下追加模型名。

```bash
mkdir -p "$RESULT_ROOT"
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/smoke_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"

set -o pipefail
python -B -u "$MODEL_DIR/inference.py" --device npu:0 --max-samples 2 --evaluate \
  | tee "$RUN_ROOT/inference.log"
```

全量推理使用独立结果根目录并移除样本上限。该命令同样执行自动评分。

```bash
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/full_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"

python -B -u "$MODEL_DIR/inference.py" --device npu:0 --evaluate \
  | tee "$RUN_ROOT/inference.log"
```

## 无 AFS 的 Ascend 910B 推理复现

以下资源准备命令从 GitHub 检出的 `910b/` 顶层目录执行，后续变量和环境激活在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
ROOT="$PWD"
MODEL="facebook__sam-vit-base"
MODEL_DIR="$ROOT/mask-generation/lirongfu/models/$MODEL"
ENV_DIR="$ROOT/env/mask-generation/mask-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
export MASK_DATASET_ROOT="$ROOT/dataset"
```

容器需有兼容的 Ascend 910B 驱动与 CANN 8.5.0。CPU 架构以目标机器为准。模型代码、共享运行器、数据、权重包和 Python 环境均须准备完整。

### 1. 准备 LVIS v1 验证数据

模型使用 LVIS v1 val 标注和对应 COCO 2017 图像。标注位于 `annotations/lvis_v1_val.json`，图片按标注中的 `coco_url` 位于 `train2017/` 或 `val2017/`。全量协议为 19,809 张图像中的 244,645 个有效实例，排除 crowd 和空真值，使用真值距离变换最大值对应的内部点提示。 [LVIS 数据来源](https://www.lvisdataset.org/dataset)

```text
910b/dataset/COCO-2017/
├── annotations/lvis_v1_val.json
├── train2017/
└── val2017/
```

按发布方说明获取数据，并将项目评测使用的文件准备到上述路径。检查标注与图像目录：

```bash
DATA_DIR="$MASK_DATASET_ROOT/COCO-2017"
test -s "$DATA_DIR/annotations/lvis_v1_val.json"
test -d "$DATA_DIR/train2017"
test -d "$DATA_DIR/val2017"
find "$DATA_DIR" -type f | wc -l
```

文件总数只能辅助检查。还需核对标注引用的全部图像和项目评测范围。数据下载直链、许可及逐文件校验信息尚未在当前记录中确认。

### 2. 创建或激活共享环境

13 个已纳入掩码任务索引的模型共用 `mask-pytorch-npu`。复用已迁移环境时按[环境说明](../../environment/README.md)保留共享基础环境，并在当前会话加载：

```bash
source "$CANN_ENV" && source "$ENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B -c 'import torch, torch_npu, transformers; print(torch.__version__, torch_npu.__version__, transformers.__version__); print(torch.ones(1, device="npu:0").item())'
```

新建环境时，先准备与目标 CPU 架构、Python 3.11、CANN 和 PyTorch 匹配的 wheel，设置 `MASK_WHEELHOUSE`。以下清单记录现场依赖，完整干净环境重建尚未验证。

```bash
source "$CANN_ENV"
: "${MASK_WHEELHOUSE:?请指定包含所需 wheel 的目录}"
NEW_ENV_DIR="${NEW_ENV_DIR:-$HOME/.venvs/mask-pytorch-npu}"
python3.11 -m venv "$NEW_ENV_DIR"
source "$NEW_ENV_DIR/bin/activate"
python -m pip install --no-index --find-links "$MASK_WHEELHOUSE" \
  -r "$ROOT/mask-generation/lirongfu/environment/requirements-910b.txt"
python -m pip check
python -B -c 'import torch, torch_npu; print(torch.ones(1, device="npu:0").item())'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

已有环境的 `pip check` 存在缺项和 CANN 标准库元数据问题，具体见[环境说明](../../environment/README.md)。新环境应补齐所需依赖并核验实际推理。

共享运行器与源码必须随模型一并提供。目标分支此前检查的提交 `9fff9e6db1b50c50e8420c174a8c3ee7ee658f30` 缺少 `mask_runtime/`，源码目录可能也不完整。检出后核对：

```bash
test -f "$ROOT/mask-generation/lirongfu/mask_runtime/launcher.py"
python - "$MODEL_DIR" "$ROOT/mask-generation/lirongfu" <<'PYCODE'
import json, sys
from pathlib import Path

model, owner = map(Path, sys.argv[1:])
manifest = json.loads((model / "inference/sources.json").read_text())
missing = sorted(str(owner / path) for path in manifest.values()
                 if not (owner / path).is_file())
print("missing sources:", len(missing))
print("\n".join(missing[:20]))
if missing:
    raise SystemExit(1)
PYCODE
```

### 3. 准备模型权重

入口读取 `weights/best_model.pth`。该文件是包含元数据、原始文件和逐文件 SHA-256 的 `mask-bundle-v1` 包，原始模型文件为 `model.safetensors`。加载器检查模型键与哈希，上游模型文件不能直接改名为该包。

```text
910b/mask-generation/lirongfu/models/facebook__sam-vit-base/
└── weights/
    └── best_model.pth
```

从项目资产取得该模型对应的权重包后检查：

```bash
test -s "$MODEL_DIR/weights/best_model.pth"
sha256sum "$MODEL_DIR/weights/best_model.pth"
```

此前检查的 GitHub 提交未包含权重目录，公开权重包地址和重建封装的工具尚未确认。

### 4. 运行推理和评测

运行器、模型源码、权重包、数据和环境准备完成后，在已激活环境的 Bash 会话中执行。冒烟阶段的 `--max-samples 2` 表示两个实例点提示。

```bash
mkdir -p "$ROOT/results/mask-generation"
RUN_ROOT="$(mktemp -d "$ROOT/results/mask-generation/facebook__sam-vit-base_smoke_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"

set -o pipefail
python -B -u "$MODEL_DIR/inference.py" --device npu:0 --max-samples 2 --evaluate \
  | tee "$RUN_ROOT/inference.log"
```

全量使用新目录并移除样本上限：

```bash
RUN_ROOT="$(mktemp -d "$ROOT/results/mask-generation/facebook__sam-vit-base_full_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"

python -B -u "$MODEL_DIR/inference.py" --device npu:0 --evaluate \
  | tee "$RUN_ROOT/inference.log"
```

`--evaluate` 自动评分。需要独立重算时，从本轮唯一标记读取评测包，再交给公共评分器：

```bash
BUNDLE="$(python -B - "$MODEL_RESULT" <<'PYCODE'
import json, sys
from pathlib import Path

markers = list((Path(sys.argv[1]) / "runs").glob("*/evaluation_bundle.json"))
if len(markers) != 1:
    raise SystemExit("需要唯一的本轮 evaluation_bundle.json")
marker = markers[0]
print((marker.parent / json.loads(marker.read_text())["bundle"]).resolve())
PYCODE
)" &&
python -B "$ROOT/mask-generation/evaluate.py" --run-dir "$BUNDLE"

cat "$BUNDLE/protocol.json"
cat "$BUNDLE/metrics.json"
```

独立评分会写入评分文件。核对同轮 `status.json`、评测包 `protocol.json` 和 `metrics.json`，全量的 `evaluation.sample_limit` 为 0，`miou` 为 0–1 的小数。完整评分包需保留协议、标注和预测分片。

## 文件改动和问题处理

- `inference.py` 调用 `lirongfu/mask_runtime/launcher.py`，模型配置见 `inference/config.json`，数据和结果目录分别通过 `MASK_DATASET_ROOT`、`MASK_RESULT_ROOT` 指定。
- 使用 Transformers SAM 的预处理、权重与点提示批次，模型及输入在 NPU 上执行。权重包以字符串路径加载以兼容现场 torch-npu 的 mmap 要求。
- 历史全量运行 `result/runs/d83b4d1ffb914c47956e73a9ba1d2efd/status.json` 的实际设备为 `npu:0`、样本上限为 0，`result/latest.json` 记录 244,645 个实例，`result/results.json` 记录 mIoU 0.5716132881。
- 2026-12-06 的 2 实例小样本记录 mIoU 0.454507。该值用于检查运行链路。
- 数据提示、匹配和聚合方式见[数据协议](../../docs/datasets-910b.md)，适配记录见 [npu_fit.md](npu_fit.md)。

## 推理入口

- `--device npu:0` 指定昇腾设备。
- `--max-samples 2` 将本模型评测限制为两个实例点提示，全量运行省略此参数。
- `--evaluate` 在推理、导出后自动评分；公共 `evaluate.py --run-dir` 可对本轮评测包独立重新评分。
- 本模型使用默认工作目录。输出根目录由 `MASK_RESULT_ROOT` 控制，运行器会在其下追加模型名和运行编号。
