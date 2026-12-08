# InternVL-14B-224px

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 1. 填写路径

在同一个 Bash 会话中执行以下命令。项目整体换挂载时修改 PROJECT_ROOT。数据、权重、共享环境分别挂载时，修改 DATA_ROOT、WEIGHTS 或 ENV_ROOT。CONDA_SH 和 CANN_ENV 按当前容器中的实际安装位置修改。结果默认写入模型的 result/，也可把 RESULT_ROOT 改为其他可写目录。

```bash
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

## 2. 激活已有共享环境

模型使用 npu-m05-feature4。在可见 910B 的容器中直接激活共享环境。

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
  python -B inference.py --weights "$WEIGHTS" --bundle "$BUNDLE" \
    --output-root "$RUN_DIR"
```

## 4. 评分

跨设备评分需要两份独立生成的特征结果，使用相同权重、样本和特征输出定义。A100 结果放在第一个位置，本次 910B 的 RUN_DIR 放在第二个位置。将 A100 的完整结果复制或挂载到评分机，再把 BASELINE_RUN 指向实际目录。有 inference/ 子目录时，路径填到直接包含 summary.json、evaluation_config.json、input_manifest.jsonl、feature_index.jsonl 和 features/ 的那一层。

评分器按样本 ID 配对。原示例的 --strict-inputs 保留，用于核对有效预处理配置。

```bash
BASELINE_RUN="/path/to/a100-results/OpenGVLab--InternVL-14B-224px/result/run_001/inference"
python -B "$TASK_DIR/evaluate.py" "$BASELINE_RUN" "$RUN_DIR" \
  --strict-inputs --output-root "$RUN_BASE/comparison"
```

### 自比快速检查

只有 910B 结果时，可以把第 3 节生成的 RUN_DIR 同时作为两项输入，检查评分流程。报告位于本次运行的 comparison_self_check/comparison_summary.json。正式跨设备评分按上方示例提供 A100 结果。

```bash
python -B "$TASK_DIR/evaluate.py" "$RUN_DIR" "$RUN_DIR" \
  --strict-inputs --output-root "$RUN_BASE/comparison_self_check"
```

## 5. 验收结果

跨设备报告位于本次运行的 comparison/comparison_summary.json。

在比较目录的 `comparison_summary.json` 中核对 `matched_images` 等于本次预期样本数，`invalid_images` 为 0。`status: measured` 表示评分完成。若使用 `--min-cosine`，按项目约定查看阈值判定。

| 登记项 | 结果文件和字段 |
| --- | --- |
| 余弦相似度 | 比较目录的 `comparison_summary.json` → `metrics.cosine.mean` |
| L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.l2_error.mean` |
| 相对 L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.relative_l2.mean` |
| 平均前向耗时（ms/图） | 两端各自运行目录的 `summary.json` → `performance.forward_mean_ms_per_image` |
