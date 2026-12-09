# SeyedAli--Remote-Sensing-UAV-image-classification 昇腾 910B 推理适配

模型来源为 `SeyedAli/Remote-Sensing-UAV-image-classification`。本目录提供昇腾 910B 图像分类推理入口，并使用分类任务的公共评分器。

## 复用 AFS 资产

环境按[环境映射表](../../environment/model_environment.csv)选择，当前映射为 `npu-m07-classification`、Python `3.10.22`；环境激活与迁移见[环境说明](../../environment/README.md)。

从模型目录运行：

```bash
cd /data/lijianxu/classification/zehong/models/SeyedAli--Remote-Sensing-UAV-image-classification
```

权重目录为 `weights`。数据资产路径为 `../../../../dataset/jonathan-roberts1___rsscn7/split_data`，服务器项目根下对应 `dataset/jonathan-roberts1___rsscn7/split_data`.

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
MODEL="SeyedAli--Remote-Sensing-UAV-image-classification"
MODEL_DIR="$PROJECT_ROOT/classification/zehong/models/SeyedAli--Remote-Sensing-UAV-image-classification"
ENV_DIR="$PROJECT_ROOT/env/shared/npu-m07-classification/bin"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$MODEL_DIR/../../../../dataset/jonathan-roberts1___rsscn7/split_data"
HF_CACHE="$MODEL_DIR/weights/.runtime_cache"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_$RANDOM"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"

source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
npu-smi info
```

运行冒烟检查（若入口支持）和全量推理，每次使用新的结果目录：

```bash
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --hf-cache "$HF_CACHE" --max-samples 1 --output-root "$SMOKE_DIR"
python -B ../../../evaluate.py --run-dir "$SMOKE_DIR"

python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --hf-cache "$HF_CACHE" --output-root "$RUN_DIR"
python -B ../../../evaluate.py --run-dir "$RUN_DIR"
```

入口拒绝覆盖已有输出目录。全量评测省略 `--max-samples`。可用参数见 `python -B inference.py --help`。

## 无 AFS 的 Ascend 910B 推理复现

以下准备从 GitHub 检出的 `910b/` 目录执行。运行容器需提供 Linux x86_64、Ascend 910B、兼容驱动及 CANN 8.5.0。

```bash
git clone --branch xu-group-910b-models --depth 1 \
  https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b

PROJECT_ROOT="$PWD"
MODEL="SeyedAli--Remote-Sensing-UAV-image-classification"
MODEL_DIR="$PROJECT_ROOT/classification/zehong/models/SeyedAli--Remote-Sensing-UAV-image-classification"
ENV_DIR="$PROJECT_ROOT/env/shared/npu-m07-classification/bin"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$MODEL_DIR/../../../../dataset/jonathan-roberts1___rsscn7/split_data"
HF_CACHE="$MODEL_DIR/weights/.runtime_cache"
```

### 1. 准备数据集

按资产清单将数据放到 `../../../../dataset/jonathan-roberts1___rsscn7/split_data` 对应位置；迁移挂载后设置 `DATASET_PATH` 指向实际数据。具体 split 与标签逻辑由模型入口定义。

```bash
test -e "$DATASET_PATH"
```

### 2. 准备模型权重

把模型资产放在 `weights`。来源、版本和文件清单见 [assets.json](assets.json)。

```text
weights/config.json
weights/model.safetensors
weights/preprocessor_config.json
```

```bash
test -s "$MODEL_DIR/weights/config.json"
test -s "$MODEL_DIR/weights/model.safetensors"
test -s "$MODEL_DIR/weights/preprocessor_config.json"
```

### 3. 创建或复用 Python 环境

优先复用环境映射中的 `npu-m07-classification`。映射记录 Python `3.10.22`。
新环境可参考映射依赖清单。它记录现有环境配置，目标容器仍需执行依赖检查和 NPU 自检。

```bash
mkdir -p "$(dirname "$ENV_DIR")"
python3 -m venv "$ENV_DIR"
source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip install -r "$PROJECT_ROOT/classification/zehong/environment/shared/npu-m07-classification/requirements.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
```

### 4. 运行推理和评测

在激活环境的 Bash 会话中执行，使用新的结果目录。

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_$RANDOM"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --hf-cache "$HF_CACHE" --max-samples 1 --output-root "$SMOKE_DIR"
python -B ../../../evaluate.py --run-dir "$SMOKE_DIR"

python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --hf-cache "$HF_CACHE" --output-root "$RUN_DIR"
python -B ../../../evaluate.py --run-dir "$RUN_DIR"
```

## 文件改动和问题处理

- `inference.py` 负责模型推理和标准化分类输出，评分由任务目录 `evaluate.py` 独立完成。
- 数据、权重及模型来源见 `assets.json`；依赖见 `requirements.txt`，环境选择见环境映射表。
- 当前环境映射验证说明：`classification_merge_one_sample_passed; full_retest_required`。
- 记录的模型版本：`fce23b7c1bc231ace0fc9b7e1062a71d71638623`。
- 已有完成记录 `result/test_01`，范围 `debug_subset`；该记录不代表全量验收。

## 推理入口

- 支持参数：`--batch-size`, `--dataset-root`, `--hf-cache`, `--max-samples`, `--num-workers`, `--output-dir`, `--output-root`, `--vision-weights`, `--warmup`, `--warmup-steps`, `--weights`, `--workers`。
- `--max-samples` 可用于小样本检查，省略时运行完整入口定义的数据范围。
- `--output-root` 指定输出目录，`--output-dir` 为兼容别名。目录存在时拒绝覆盖。
- 检查 `inference_output.json`、`evaluation_summary.json` 和评分包中的 `metrics.json`。
