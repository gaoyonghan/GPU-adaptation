# facebook/sam3 · 昇腾 910B

本模型按固定提示和数据协议生成掩码，公共评分器计算 mIoU。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [掩码任务](../../../README.md) · [适配记录](npu_fit.md)

| 数据集 | 评测范围 | 全量样本范围 |
| --- | --- | --- |
| `SACo-Gold` | 公开的 7 个图像子集；查询/标注记录按已发布清单执行。 | 历史前向查询数 168,202；评分单元见 protocol.json |

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `mask-generation/`、`dataset/` 和 `env/` 的项目根目录。整体换挂载点时只需修改这一项。数据或环境单独挂载时，再修改对应变量。各步骤在同一个 Bash 会话执行。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="facebook__sam3"
MODEL_DIR="$PROJECT_ROOT/mask-generation/lirongfu/models/$MODEL"
ENV_DIR="$ENV_ROOT/mask-generation/mask-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
export MASK_DATASET_ROOT="$PROJECT_ROOT/dataset"
RESULT_ROOT="$MODEL_DIR/result"
```

权重默认读取 `$MODEL_DIR/weights/best_model.pth`，其中包含原生权重及配置，不能当作普通 state_dict 单独加载。数据位于 `$MASK_DATASET_ROOT/SACo-Gold/`，保留既有清单、标注和目录布局。具体协议见[数据说明](../../docs/datasets-910b.md)。

全量按顺序处理七个子集：MetaCLIP 名词短语、SA-1B 名词短语、属性、拥挤场景、Wiki 常见概念、Wiki 食物饮料及 Wiki 体育器材。共 **168,202 个前向查询、504,606 个评分单元**；每个查询与三位标注者的 GT 配对。保留 batch size 1、workers 4、BF16，以及原 shuffle、pin_memory、drop_last 设置。项目 mIoU 与官方 cgF1 分别解释。

## 2. 加载并激活环境

复用 `mask-pytorch-npu`；整体迁移时保留 `env/shared/npu-m05-feature4` 基础环境及相对布局。推理和独立 CPU 评分使用同一环境。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

没有现成环境时，参见[可选安装步骤](../../environment/README.md#可选新建环境)。

## 3. 小样本推理

以下处理 **2 个MetaCLIP 查询**。`--max-samples` 的单位由模型协议决定，不能统一理解为图片数。

```bash
mkdir -p "$RESULT_ROOT"
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/smoke_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$MASK_RESULT_ROOT/$MODEL"
unset BUNDLE
WORK_DIR="$(mktemp -d /tmp/mask-npu.XXXXXX)"
INFER_LOG="$RUN_ROOT/inference.log"
cd "$PROJECT_ROOT" &&
  set -o pipefail &&
  python -B -u "$MODEL_DIR/inference.py" --device npu:0 --max-samples 2 --work-dir "$WORK_DIR" | tee "$INFER_LOG" &&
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

## 4. 独立评分本轮结果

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

## 5. 全量运行

全量命令不带样本上限，使用另一独立结果根目录。保留模型默认的提示批次、精度和数据协议，不统一传入 `--batch-size`。

```bash
mkdir -p "$RESULT_ROOT"
RUN_ROOT="$(mktemp -d "$RESULT_ROOT/full_XXXXXX")"
export MASK_RESULT_ROOT="$RUN_ROOT"
MODEL_RESULT="$MASK_RESULT_ROOT/$MODEL"
unset BUNDLE
WORK_DIR="$(mktemp -d /tmp/mask-npu.XXXXXX)"
INFER_LOG="$RUN_ROOT/inference.log"
cd "$PROJECT_ROOT" &&
  set -o pipefail &&
  python -B -u "$MODEL_DIR/inference.py" --device npu:0 --work-dir "$WORK_DIR" --evaluate | tee "$INFER_LOG" &&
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

该命令包含自动评分；需要独立复核时，继续执行第 4 节，读取本轮结果包。

## 6. 验收结果

以同一轮的完成状态、样本范围和 mIoU 为主要验收依据。

| 位置 | 核对内容 |
| --- | --- |
| `$MODEL_RESULT/runs/<运行编号>/status.json` | 核对模型、设备和样本上限；推理成功为 `inferred`，带自动评分成功为 `passed`。独立评分以评测文件为准，不要求它回写推理状态。 |
| `$BUNDLE/protocol.json` | `complete=true`；核对模型、数据集、样本范围及 `evaluation.sample_limit`。全量为 0。 |
| `$BUNDLE/metrics.json` | `miou` 为主指标，取值 0–1；登记百分比时乘 100。核对评分单元和记录数与协议一致。 |
| `$MODEL_RESULT/runs/<运行编号>/results.json` | 同一轮评分摘要。 |

小样本不能替代全量精度。mIoU 的提示、匹配和聚合策略以[数据协议](../../docs/datasets-910b.md)为准；它不是 COCO Mask AP。运行日志位于同编号的 `stdout.log`。前向计时文件仅作为辅助记录，具体口径见适配记录。

重新打开会话后，填写路径、激活环境，并将 `MASK_RESULT_ROOT` 设为原 `RUN_ROOT`，`MODEL_RESULT` 设为其下本模型目录，再执行第 4 节；不要使用另一次运行的包。
