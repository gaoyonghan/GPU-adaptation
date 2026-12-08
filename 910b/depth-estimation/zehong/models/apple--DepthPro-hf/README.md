# DepthPro-hf

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 1. 填写路径

在同一个 Bash 会话中执行以下命令。项目整体换挂载时修改 PROJECT_ROOT。数据、权重、共享环境分别挂载时，修改 DATA_ROOT、WEIGHTS 或 ENV_ROOT。CONDA_SH 和 CANN_ENV 按当前容器中的实际安装位置修改。结果默认写入模型的 result/，也可把 RESULT_ROOT 改为其他可写目录。

```bash
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/depth-estimation"
MODEL_DIR="$TASK_DIR/zehong/models/apple--DepthPro-hf"
ENV_DIR="$ENV_ROOT/npu-m03-depth"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源和权重版本见 [assets.json](assets.json)。

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/model.safetensors`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset` |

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
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --dataset NYUv2 \
    --output-root "$RUN_DIR"
```

运行后查看 `evaluation_config.json` 中的设备、数据根目录、数据集、样本上限、批大小和预热次数。前向计时与处理样本数见 `inference_summary.json`。即使传入 `--max-samples 1`，入口也会先检查 NYUv2 测试列表中的 654 条记录及其图像和 GT 文件。

## 4. 评分

评分沿用当前 Bash 会话中的 RUN_DIR，读取本次推理保存的预测及数据协议。

```bash
python -B "$TASK_DIR/evaluate.py" --run-dir "$RUN_DIR"
```

评分读取保存的深度预测、数据协议与真实深度，输出 AbsRel、RMSE、Log10 和 delta 指标。尺度对齐、裁剪和深度范围按 prediction_type 与数据协议处理，详见任务 README。

NYUv2 使用 654 图测试列表，预测为米制深度，焦距由模型估计。前向计时采用设备事件包围 model.forward，默认预热 3 次，每批 1 图。

## 5. 验收结果

在本次输出目录核对成功、跳过和失败样本数。用同一次全量运行的同一数据集登记以下指标，将 `<数据集>` 替换为实际键名，例如 `NYUv2`。

| 指标 | 结果文件与 JSON 字段 |
| --- | --- |
| AbsRel | `summary.json` → `datasets.<数据集>.metrics.abs_rel` |
| δ1 | `summary.json` → `datasets.<数据集>.metrics.delta1` |
| 平均前向耗时（ms/图） | `inference_summary.json` → `datasets.<数据集>.mean_forward_ms`。评分后同值见 `summary.json` → `datasets.<数据集>.evaluation.forward_ms_per_image`。 |
