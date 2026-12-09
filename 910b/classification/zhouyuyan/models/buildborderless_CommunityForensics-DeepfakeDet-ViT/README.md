# buildborderless_CommunityForensics-DeepfakeDet-ViT 昇腾 910B 推理适配

本目录提供 buildborderless_CommunityForensics-DeepfakeDet-ViT 的 Ascend 910B 图像分类推理适配。历史验收使用 `dataset/AIGCDetectionBenchmark_ADM_test`，正式评分样本数为 12000。本目录提供推理与评测入口，不包含训练入口。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 复用 AFS 资产

复用分类组共享环境 `zhouyuyan-910b`。环境映射见 [model_environment.csv](../../environment/model_environment.csv)，环境说明见 [环境 README](../../environment/README.md)，依赖快照见 [zhouyuyan-910b.txt](../../environment/zhouyuyan-910b.txt)。记录版本为 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。

设置项目根目录后，在同一 Bash 会话执行：

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="buildborderless_CommunityForensics-DeepfakeDet-ViT"
MODEL_DIR="$PROJECT_ROOT/classification/zhouyuyan/models/$MODEL"
ENV_DIR="$ENV_ROOT/zhouyuyan/classification/zhouyuyan-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
DATASET_PATH="$DATA_ROOT/AIGCDetectionBenchmark_ADM_test"
RESULT_ROOT="$MODEL_DIR/result"

source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
npu-smi info
```

数据放在 `$DATASET_PATH`，权重放在 `$MODEL_DIR/weights/`。使用与本模型对应的项目数据和已校验权重。数据要求、预处理和来源记录见模型内的 `inference/`、`weights/` 及适配说明。

### 运行推理和评测

本模型使用统一推理入口。以下命令保留原模型参考 batch size、workers、warmup 和推理参数。先运行 1 张图的冒烟检查，再执行全量推理。每次运行生成独立目录：

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_$RANDOM"
SMOKE_NAME="smoke_$RUN_TAG"
SMOKE_DIR="$RESULT_ROOT/$SMOKE_NAME"
FULL_NAME="full_$RUN_TAG"
FULL_DIR="$RESULT_ROOT/$FULL_NAME"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
    --batch-size 8 --workers 4 --warmup 2 \
    --limit 1 --run-name "$SMOKE_NAME"

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
    --batch-size 8 --workers 4 --warmup 2 \
     --run-name "$FULL_NAME"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$FULL_DIR"
```

冒烟阶段通过 `--limit 1` 限制样本数；全量运行删除该参数。数据路径和参考参数应与已验证的配置一致。每次执行需使用新的结果目录。

## 无 AFS 的 Ascend 910B 推理复现

以下命令从 GitHub 克隆的 `910b/` 目录执行。容器需提供 Linux x86_64、Ascend 910B 驱动、CANN 8.5.0 和 Python 3.11.16。将配套数据与权重资产放入模型目录：

```bash
git clone --branch xu-group-910b-models --depth 1   https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b
PROJECT_ROOT="$PWD"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="buildborderless_CommunityForensics-DeepfakeDet-ViT"
MODEL_DIR="$PROJECT_ROOT/classification/zhouyuyan/models/$MODEL"
ENV_DIR="$ENV_ROOT/zhouyuyan/classification/zhouyuyan-910b"
DATASET_PATH="$DATA_ROOT/AIGCDetectionBenchmark_ADM_test"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 创建或复用 Python 环境

已有共享环境时直接激活。新建环境时安装分类组依赖快照：

```bash
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), sys.version'
mkdir -p "$(dirname "$ENV_DIR")"
python3.11 -m venv "$ENV_DIR"
source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip install   --index-url https://pypi.org/simple   --extra-index-url https://download.pytorch.org/whl/cpu   -r "$PROJECT_ROOT/classification/zhouyuyan/environment/zhouyuyan-910b.txt"
python -m pip check
```

### 2. 运行冒烟推理、全量推理和评测

本模型使用统一推理入口。以下命令保留原模型参考 batch size、workers、warmup 和推理参数。先运行 1 张图的冒烟检查，再执行全量推理。每次运行生成独立目录：

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_$RANDOM"
SMOKE_NAME="smoke_$RUN_TAG"
SMOKE_DIR="$RESULT_ROOT/$SMOKE_NAME"
FULL_NAME="full_$RUN_TAG"
FULL_DIR="$RESULT_ROOT/$FULL_NAME"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
    --batch-size 8 --workers 4 --warmup 2 \
    --limit 1 --run-name "$SMOKE_NAME"

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
    --batch-size 8 --workers 4 --warmup 2 \
     --run-name "$FULL_NAME"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$FULL_DIR"
```

冒烟阶段通过 `--limit 1` 限制样本数；全量运行删除该参数。数据路径和参考参数应与已验证的配置一致。每次执行需使用新的结果目录。

## 文件架构

```text
buildborderless_CommunityForensics-DeepfakeDet-ViT/
├── fusion_result.json
├── inference.py
├── inference/
├── npu_reference.json
├── weights/
```

`inference.py` 为推理入口，`inference/` 保存模型配置与适配代码，`weights/` 保存权重，`result/` 保存推理和评测产物。依赖见 `requirements.txt` 或 `inference/environment.json`，完整环境快照见 `../../environment/zhouyuyan-910b.txt`。

## 验收结果与评测指标

- `$RUN_DIR/metrics.json` 记录各评分分支的指标；Top-1 字段为 `metrics.top1_accuracy`，以实际指标状态为准。
- `$RUN_DIR/forward_timing.json` 中的 `amortized_forward_ms_per_image` 记录平均前向耗时（ms/图）。
- `$RUN_DIR/inference_output.json` 记录推理输出；`$RUN_DIR/evaluation_summary.json` 记录评分状态。

### 历史适配结果与口径

以下为历史运行记录，仅对应所列数据范围和运行配置。新运行的结果以其输出目录中的指标文件为准。

- 数据集 $DATA_ROOT/AIGCDetectionBenchmark_ADM_test；正式评分样本数 12000。
- 指标 top1_accuracy 93.5083%；accuracy 93.5083%；balanced_accuracy 93.5083%；weighted_f1 93.4823%。
- 正式结果 result/run_910b_001/；冒烟结果 result/run_smoke/。

- External matched-label evaluation; no claim of reproducing author metrics.
- Original full output head retained; scores use all native candidates.
- Classes absent from dataset remain output candidates; dataset coverage is explicitly recorded.
- Per-image timing is amortized across the batch, not batch-size-one latency.

权重、数据口径及适配说明见 [NPU_ADAPTATION.md](NPU_ADAPTATION.md)。

## 推理入口

- `--dataset` 指定数据目录，服务器路径为 `/data/lijianxu/dataset/AIGCDetectionBenchmark_ADM_test`。
- `--device npu:0` 指定昇腾设备。
- `--batch-size`、`--workers`、`--warmup` 沿用上方参考命令中的数值。
- `--limit 1` 执行冒烟推理，全量运行时删除该参数。
- `--run-name` 或 `--output-root` 指定结果位置，每次运行需使用新目录。
