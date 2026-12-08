# abhilash88_age-gender-prediction · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="abhilash88_age-gender-prediction"
MODEL_DIR="$PROJECT_ROOT/classification/zhouyuyan/models/$MODEL"
ENV_DIR="$ENV_ROOT/zhouyuyan/classification/zhouyuyan-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
DATASET_PATH="$DATA_ROOT/FairFace025_validation"
```

`CANN_ENV` 指向当前容器的 CANN 初始化脚本；已有环境直接复用，不需要解包或重新安装。环境及其共享基础环境须保留项目内的相对布局，详见环境说明。

## 2. 加载并激活环境

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

> 当前代码阻塞：当前入口固定的 `EVALUATOR_SHA` 与项目现有 `classification/evaluate.py` 的哈希不一致，校验会阻止运行。需先解决此问题才能执行下述流程。历史适配结果见文末。

## 3. 推理

以下为单样本功能检查，结果使用新的目录。全量运行按下文说明调整样本范围，不要复用已有结果目录。

```bash
mkdir -p "$RESULT_ROOT"
RUN_NAME="run_$(date +%Y%m%d_%H%M%S)_${RANDOM}"
RUN_DIR="$RESULT_ROOT/$RUN_NAME"
cd "$MODEL_DIR" &&
  python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
    --batch-size 8 --workers 4 --warmup 2 \
    --limit 1 --run-name "$RUN_NAME"
```

全量推理删除 `--limit 1`（默认 0 表示全量）。batch-size、workers 和 warmup 使用 NPU 参考记录中的固定值。输出固定在模型的 `result/` 下，权重固定使用模型内的 `weights/`，入口不支持独立的权重或结果根目录参数。

## 4. 评分

对 `$RUN_DIR` 中的推理结果评分。在同一个 Bash 会话继续执行。

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

## 5. 验收结果

- `$RUN_DIR/metrics.json` 记录各评分分支的指标；Top-1 字段为 `metrics.top1_accuracy`，以实际指标状态为准。
- `$RUN_DIR/forward_timing.json` 中的 `amortized_forward_ms_per_image` 记录平均前向耗时（ms/图）。
- `$RUN_DIR/inference_output.json` 记录推理输出；`$RUN_DIR/evaluation_summary.json` 记录评分状态。

### 历史适配结果与口径

以下为历史运行记录，仅对应所列数据范围和运行配置。新运行的结果以其输出目录中的指标文件为准。

- 数据集 $DATA_ROOT/FairFace025_validation；正式评分样本数 10954。
- 指标 top1_accuracy 86.6898%；accuracy 86.6898%；balanced_accuracy 86.9859%；weighted_f1 86.6886%。
- 正式结果 result/run_910b_001/；冒烟结果 result/run_smoke/。

- External matched-label evaluation; no claim of reproducing author metrics.
- Original full output head retained; scores use all native candidates.
- Classes absent from dataset remain output candidates; dataset coverage is explicitly recorded.
- Per-image timing is amortized across the batch, not batch-size-one latency.
- Top-1 is gender classification only. Both native heads ran; exact age MAE is not scored because this replacement dataset only has age bins.

权重、数据口径及适配说明见 [NPU_ADAPTATION.md](NPU_ADAPTATION.md)。
