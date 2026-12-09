# Illia56--Illia56-Military-Aircraft-Detection 昇腾 910B 推理适配

本模型在 Ascend 910B 上完成分类推理和统一评测。下文保留既有运行的数据范围与评测口径。

## 复用 AFS 资产

使用分类组共享环境 `zhangqiao-classification-910b`。环境映射见 [model_environment.csv](../../environment/model_environment.csv)，环境复用与迁移方法见 [环境说明](../../environment/README.md)。环境快照记录 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu 和 torch-npu 2.7.1.post2。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
MODEL_DIR="$PROJECT_ROOT/classification/zhangqiao/models/Illia56--Illia56-Military-Aircraft-Detection"
ENV_DIR="$PROJECT_ROOT/env/zhangqiao/classification/zhangqiao-classification-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
DATASET_PATH="$DATA_ROOT/Military-Aircraft-Detection"
WEIGHTS="$MODEL_DIR/weights"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"

source "$CANN_ENV" &&
source "$ENV_DIR/bin/activate" &&
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)' &&
npu-smi info
```

执行冒烟和全量推理。入口会自动调用公共分类评分器，输出目录应为模型 `result/` 下不存在的新目录。

```bash
cd "$MODEL_DIR"
python -B inference.py --dataset "$DATASET_PATH" --weights "$WEIGHTS" --device npu:0 --batch-size 32 --phase smoke --max-images 1 --output-root "$SMOKE_DIR"

python -B inference.py --dataset "$DATASET_PATH" --weights "$WEIGHTS" --device npu:0 --batch-size 32 --phase full --output-root "$RUN_DIR"
```

独立重新评分已有结果：

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

## 无 AFS 的 Ascend 910B 推理复现

以下命令从 GitHub 检出的 `910b/` 目录执行。运行容器需具备兼容的 Ascend 910B 驱动和 CANN 8.5.0。数据、权重和运行环境需分别准备。

```bash
git clone --branch xu-group-910b-models --depth 1 \
  https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b
PROJECT_ROOT="$PWD"
DATA_ROOT="$PROJECT_ROOT/dataset"
MODEL_DIR="$PROJECT_ROOT/classification/zhangqiao/models/Illia56--Illia56-Military-Aircraft-Detection"
DATASET_PATH="$DATA_ROOT/Military-Aircraft-Detection"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$PROJECT_ROOT/env/zhangqiao/classification/zhangqiao-classification-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
```

### 1. 准备评测数据

将项目评测使用的数据复制或挂载到 `$DATASET_PATH`。评测资产包含：

需保留 43 个类别目录，完整列表见 [model_config.json](inference/model_config.json) 的 `dataset_required`。

数据及权重使用其他位置时，修改对应变量。数据划分、标签映射和评测范围沿用模型原有配置，见本页历史记录及模型目录中的配置。

### 2. 准备模型权重

模型来源 [Hugging Face 模型页](https://huggingface.co/Illia56/Illia56-Military-Aircraft-Detection)。将本次适配使用的权重及配置放入 `$WEIGHTS`，运行所需文件包括：

- `model.safetensors`
- `config.json`
- `preprocessor_config.json`

可按各文件在模型页的来源准备，或复制项目中已验证的模型资产。模型运行时使用本地权重。

### 3. 创建或复用 Python 环境

将已验证的 `zhangqiao-classification-910b` 环境及其共享基础环境挂载到 `$ENV_DIR`，按[环境说明](../../environment/README.md)处理迁移路径：

```bash
source "$CANN_ENV" &&
source "$ENV_DIR/bin/activate" &&
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

环境的软件包版本记录在 [zhangqiao-classification-910b.txt](../../environment/zhangqiao-classification-910b.txt)。该快照包含服务器本地路径，新建环境时需准备这些路径对应的软件包，完成依赖安装后再运行 NPU 检查。

### 4. 运行推理和评测

在已激活环境的 Bash 会话执行，使用独立的冒烟和全量结果目录：

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"
cd "$MODEL_DIR"
python -B inference.py --dataset "$DATASET_PATH" --weights "$WEIGHTS" --device npu:0 --batch-size 32 --phase smoke --max-images 1 --output-root "$SMOKE_DIR"

python -B inference.py --dataset "$DATASET_PATH" --weights "$WEIGHTS" --device npu:0 --batch-size 32 --phase full --output-root "$RUN_DIR"
```

推理入口自动执行统一评分。必要时可再次运行 `python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"`。

## 文件改动和问题处理

- `$RUN_DIR/metrics.json` 记录各评分分支的指标；Top-1 字段为 `metrics.top1_accuracy`，以实际指标状态为准。
- `$RUN_DIR/forward_timing.json` 中的 `mean_forward_ms_per_image` 记录平均前向耗时（ms/图）。
- `$RUN_DIR/inference_output.json` 记录推理输出；`$RUN_DIR/evaluation_summary.json` 记录评分状态。

### 历史适配结果与口径

以下为历史运行记录，仅对应所列数据范围和运行配置。新运行的结果以其输出目录中的指标文件为准。

- 数据集 `dataset/Military-Aircraft-Detection`；正式评分样本数 4300。
- 指标 top1_accuracy 60.6744%；top5_accuracy 87.3721%；accuracy 60.6744%；balanced_accuracy 60.6744%；weighted_f1 57.4720%。
- 正式结果 result/run_910b_001/；冒烟结果 result/run_smoke/。

- No independent test split supplied; overlap with model training data is unverified.
- Uploaded data contains 43 of 46 output classes; J10, KC135, Su25 are absent. Full 46-class logits are retained for Top1/Top5.

## 推理入口

- `inference.py` 使用上面列出的参数运行本模型的冒烟或全量推理。
- `--phase smoke` 配合示例中的样本数参数进行单样本检查，`--phase full` 运行该模型原定评测范围。
- 权重和数据路径以本模型命令中的参数为准。输出目录需位于本模型的 `result/` 中，且不能已经存在。
