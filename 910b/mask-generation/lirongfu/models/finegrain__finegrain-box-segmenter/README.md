# finegrain/finegrain-box-segmenter · 昇腾 910B

本模型按固定提示和数据协议生成掩码，公共评分器计算 mIoU。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [掩码任务](../../../README.md) · [适配记录](npu_fit.md)

| 数据集 | 评测范围 | 全量样本范围 |
| --- | --- | --- |
| `finegrain-product-masks-lite` | 公开轻量产品图掩码评测集。 | 120 个样本 |

## 复用 AFS 资产

### 1. 填写路径

以下命令从本模型目录执行。各步骤在同一个 Bash 会话执行。

```bash
cd /data/lijianxu/mask-generation/lirongfu/models/finegrain__finegrain-box-segmenter
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="finegrain__finegrain-box-segmenter"
MODEL_DIR="$PROJECT_ROOT/mask-generation/lirongfu/models/$MODEL"
ENV_DIR="$ENV_ROOT/mask-generation/mask-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
export MASK_DATASET_ROOT="$PROJECT_ROOT/dataset"
RESULT_ROOT="$MODEL_DIR/result"
```

权重默认读取 `$MODEL_DIR/weights/best_model.pth`，其中包含原生权重及配置，不能当作普通 state_dict 单独加载。数据位于 `$MASK_DATASET_ROOT/finegrain-product-masks-lite/`，保留既有清单、标注和目录布局。具体协议见[数据说明](../../docs/datasets-910b.md)。

### 2. 加载并激活环境

复用 `mask-pytorch-npu`；整体迁移时保留 `env/shared/npu-m05-feature4` 基础环境及相对布局。推理和独立 CPU 评分使用同一环境。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

没有现成环境时，参见[可选安装步骤](../../environment/README.md#可选新建环境)。

### 3. 小样本推理

以下处理 **2 个图像**。`--max-samples` 的单位由模型协议决定，不能统一理解为图片数。

```bash
mkdir -p "$RESULT_ROOT"
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/smoke_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$MASK_RESULT_ROOT/$MODEL"
unset BUNDLE
WORK_DIR="$(mktemp -d /tmp/mask-npu.XXXXXX)"
INFER_LOG="$RUN_ROOT/inference.log"
set -o pipefail &&
  python -B -u "$MODEL_DIR/inference.py" --device npu:0 --work-dir "$WORK_DIR" --max-samples 2 | tee "$INFER_LOG" &&
BUNDLE="$(python -B - "$MODEL_RESULT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
markers = list((root / "runs").glob("*/evaluation_bundle.json"))
if len(markers) != 1:
    raise SystemExit("请选择仅包含本轮运行的 MODEL_RESULT")
marker = markers[0]
print((marker.parent / json.loads(marker.read_text())["bundle"]).resolve())
PY
)"
```

每次使用新的结果根目录。`MASK_RESULT_ROOT` 是运行器已有的输出覆盖变量，程序会在其下追加模型名，得到 `MODEL_RESULT`；本次输出与历史汇总分开保存。`WORK_DIR` 位于项目之外，用于权重解包和中间预测；传入该参数的模型成功后会清理工作目录，中断后可按签名复用原目录。

该命令只推理并导出评测包，需继续执行下一节完成评分。

### 4. 独立评分本轮结果

从本轮唯一的 `evaluation_bundle.json` 读取实际包路径，避免把小样本误指向历史全量包。保持 `MASK_RESULT_ROOT` 与推理时一致。

```bash
BUNDLE="$(python -B - "$MODEL_RESULT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
markers = list((root / "runs").glob("*/evaluation_bundle.json"))
if len(markers) != 1:
    raise SystemExit("请选择仅包含本轮运行的 MODEL_RESULT")
marker = markers[0]
value = json.loads(marker.read_text())
print((marker.parent / value["bundle"]).resolve())
PY
)" &&
  python -B "$PROJECT_ROOT/mask-generation/evaluate.py" --run-dir "$BUNDLE"
```

独立评分不加载模型或重新推理，会写入包内 `metrics.json` 和同编号运行的评分文件。`--output` 仅改变汇总 JSON 位置，不是只读选项。

### 5. 全量运行

全量命令不带样本上限，使用另一独立结果根目录。保留模型默认的提示批次、精度和数据协议，不统一传入 `--batch-size`。

```bash
mkdir -p "$RESULT_ROOT"
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/full_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$MASK_RESULT_ROOT/$MODEL"
unset BUNDLE
WORK_DIR="$(mktemp -d /tmp/mask-npu.XXXXXX)"
INFER_LOG="$RUN_ROOT/inference.log"
set -o pipefail &&
  python -B -u "$MODEL_DIR/inference.py" --device npu:0 --work-dir "$WORK_DIR" | tee "$INFER_LOG" &&
BUNDLE="$(python -B - "$MODEL_RESULT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
markers = list((root / "runs").glob("*/evaluation_bundle.json"))
if len(markers) != 1:
    raise SystemExit("请选择仅包含本轮运行的 MODEL_RESULT")
marker = markers[0]
print((marker.parent / json.loads(marker.read_text())["bundle"]).resolve())
PY
)"
```

导出完成后执行第 4 节独立评分；未执行评分前，`inferred` 仅表示推理和导出完成。

### 6. 验收结果

以同一轮的完成状态、样本范围和 mIoU 为主要验收依据。

| 位置 | 核对内容 |
| --- | --- |
| `$MODEL_RESULT/runs/<运行编号>/status.json` | 核对模型、设备和样本上限；推理成功为 `inferred`，带自动评分成功为 `passed`。独立评分以评测文件为准，不要求它回写推理状态。 |
| `$BUNDLE/protocol.json` | `complete=true`；核对模型、数据集、样本范围及 `evaluation.sample_limit`。全量为 0。 |
| `$BUNDLE/metrics.json` | `miou` 为主指标，取值 0–1；登记百分比时乘 100。核对评分单元和记录数与协议一致。 |
| `$MODEL_RESULT/runs/<运行编号>/results.json` | 同一轮评分摘要。 |

小样本不能替代全量精度。mIoU 的提示、匹配和聚合策略以[数据协议](../../docs/datasets-910b.md)为准；它不是 COCO Mask AP。运行日志位于同编号的 `stdout.log`。前向计时文件仅作为辅助记录，具体口径见适配记录。

重新打开会话后，填写路径、激活环境，并将 `MASK_RESULT_ROOT` 设为原 `RUN_ROOT`，`MODEL_RESULT` 设为其下本模型目录，再执行第 4 节；不要使用另一次运行的包。

## 无 AFS 的 Ascend 910B 掩码生成复现

从 GitHub 检出的仓库根目录进入 `910b/`，以下命令均从该目录执行，并在同一个 Bash 会话中使用变量和已激活环境。

```bash
cd 910b
ROOT="$PWD"
MODEL="finegrain__finegrain-box-segmenter"
MODEL_DIR="$ROOT/mask-generation/lirongfu/models/$MODEL"
export MASK_DATASET_ROOT="$ROOT/dataset"
```

### 数据

保留 `data/test-00000-of-00001.parquet`，公开 test 划分共 120 条，记录包含图像与真值掩码，入口从真值生成框提示。 [数据来源](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite)

预期数据根目录为 `dataset/finegrain-product-masks-lite/`。先检查已有文件。仅当引用的全部媒体和标注均存在、数量符合上述范围时复用；下面的命令列出清单和文件数量，不能代替逐引用完整性检查。

```bash
test -d "$MASK_DATASET_ROOT/finegrain-product-masks-lite"
find "$MASK_DATASET_ROOT/finegrain-product-masks-lite" -type f | wc -l
```

可在安装 `huggingface_hub` 后下载发布快照到临时目录，核对目录与清单后再使用。快照下载的版本是数据源记录中的已检查版本。

```bash
python -m pip install 'huggingface_hub==0.36.2'
python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="finegrain/finegrain-product-masks-lite", repo_type="dataset", revision="17c618f809f87091e35533e0c4dacda065448d7d", local_dir="dataset/finegrain-product-masks-lite.download")'
```

检查快照中的媒体和标注后，将其整理为上述目录；若目标目录已有数据，先保留原目录。

检查 parquet 行数。

```bash
python -c 'import pyarrow.parquet as p; x=p.ParquetFile("dataset/finegrain-product-masks-lite/data/test-00000-of-00001.parquet"); print(x.metadata.num_rows); assert x.metadata.num_rows == 120'
```

### 环境与源码

目标分支提交 `9fff9e6db1b50c50e8420c174a8c3ee7ee658f30` 的 `mask-generation/lirongfu/` 缺少入口导入的 `mask_runtime/`，也缺少源码映射可能引用的 `sources/` 和 `maintained_sources/`。先由仓库维护者补齐这些文件，再继续推理。可执行以下检查定位缺失项。

```bash
test -f "$ROOT/mask-generation/lirongfu/mask_runtime/launcher.py"
python - "$MODEL_DIR" "$ROOT/mask-generation/lirongfu" <<'PYCODE'
import json, sys
from pathlib import Path
model, owner = map(Path, sys.argv[1:])
manifest = json.loads((model / 'inference/sources.json').read_text())
missing = sorted({str(owner / v) for v in manifest.values() if not (owner / v).is_file()})
print('missing sources:', len(missing))
print('\n'.join(missing[:20]))
if missing:
    raise SystemExit(1)
PYCODE
```

环境映射为 `mask-pytorch-npu`，与映射表中的 13 个模型共享 `env/mask-generation/mask-pytorch-npu`。现场记录使用 Python 3.11.16、CANN 8.5.0、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2 和 Transformers 4.51.3，后端为 PyTorch NPU。CPU 架构以目标机器 `uname -m` 为准。

```bash
uname -m
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source "$ROOT/env/mask-generation/mask-pytorch-npu/bin/activate"
python --version
python -m pip check
python -c 'import torch, torch_npu, transformers; print(torch.__version__, torch_npu.__version__, transformers.__version__); print(torch.ones(1, device="npu:0"))'
```

仓库中的 `mask-generation/lirongfu/environment/requirements-910b.txt` 是现场版本清单。公开源上针对目标 CPU、Python 和 CANN 的全部 wheel 及其组合尚未验证，现有环境记录亦有 `pip check` 缺项。获取适配 wheel 并解决依赖后才能建立通过上述检查的环境。

### 权重

入口读取 `mask-generation/lirongfu/models/finegrain__finegrain-box-segmenter/weights/best_model.pth`。这是包含元数据、原始文件和逐文件 SHA-256 的 `mask-bundle-v1`，加载器在解包时检查模型键与哈希。配置列出的原始文件为 `model.safetensors`。上游模型文件不能直接改名为这个包。目标分支已检查的模型目录没有 `weights/`，公开包下载地址和可重建该封装的工具尚未确认，需取得该模型对应的包才能执行。

```bash
test -s "$MODEL_DIR/weights/best_model.pth"
sha256sum "$MODEL_DIR/weights/best_model.pth"
```

### 推理和评分

在运行器、模型源码、有效权重包、数据及环境均准备完成后执行。每次使用独立结果根目录，程序在其下追加模型目录名。`--max-samples` 在此模型中以样本计数，冒烟只验证链路。

```bash
mkdir -p "$ROOT/results/mask-generation"
RUN_ROOT="$(mktemp -d "$ROOT/results/mask-generation/finegrain__finegrain-box-segmenter_smoke_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"
set -o pipefail
python -B -u "$MODEL_DIR/inference.py" --device npu:0 --max-samples 2 --evaluate | tee "$RUN_ROOT/inference.log"
```

全量使用新目录并移除样本上限。

```bash
RUN_ROOT="$(mktemp -d "$ROOT/results/mask-generation/finegrain__finegrain-box-segmenter_full_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$RUN_ROOT/$MODEL"
python -B -u "$MODEL_DIR/inference.py" --device npu:0 --evaluate | tee "$RUN_ROOT/inference.log"
```

重新评分当前运行，从唯一标记读取评测包路径。

```bash
BUNDLE="$(python - "$MODEL_RESULT" <<'PYCODE'
import json, sys
from pathlib import Path
markers = list((Path(sys.argv[1]) / 'runs').glob('*/evaluation_bundle.json'))
if len(markers) != 1:
    raise SystemExit('需要唯一的本轮 evaluation_bundle.json')
marker = markers[0]
print((marker.parent / json.loads(marker.read_text())['bundle']).resolve())
PYCODE
)" &&
python -B "$ROOT/mask-generation/evaluate.py" --run-dir "$BUNDLE"
cat "$BUNDLE/protocol.json"
cat "$BUNDLE/metrics.json"
```

评分输入为完整评测包，包含 `protocol.json`、清单引用的 `annotations/` 与 `predictions/` 分片。迁移评分时保留整个包及其运行标记和元数据。核对 `protocol.json` 的 `complete`、模型、数据集、样本数和 `evaluation.sample_limit`，全量上限为 0。提示方式对照本页协议及同轮 `execution_config.json`，同时检查同轮 `runs/` 下的 `status.json`、日志及评分文件。评分成功后登记指标。

公共评分器按对应提示配对预测和真值，使用 RLE 或二值掩码计算交并比。实例集合按最大 IoU 一对一匹配，未匹配实例记 0，双方均为空记 1。视频先对对象的帧求均值，再对对象求均值。需要对齐图像网格时使用最近邻，长宽比例不符会报错。`miou` 范围为 0–1，登记百分比时乘以 100。
