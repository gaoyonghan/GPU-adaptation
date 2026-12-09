# aaraki--vit-base-patch16-224-in21k-finetuned-cifar10 昇腾 910B 推理适配

在 Ascend 910B 的 `npu:0` 完成 CIFAR-10 test 全量推理和统一分类评测，共 10,000 张图。模型使用本地 Vision Transformer 检查点。冒烟阶段默认选取 10 张图，也可用 `--limit` 设置数量。本模型目录提供推理入口。

## 复用 AFS 资产

复用分类组环境 `zhangqiao-classification-910b`。环境映射见 [model_environment.csv](../../environment/model_environment.csv)，复用和迁移说明见 [环境说明](../../environment/README.md)。归档运行使用 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2、Transformers 4.47.0。

从模型目录运行：

```bash
cd /data/lijianxu/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10
```

服务器数据集为 `/data/lijianxu/dataset/cifar-10-batches-py`，模型权重位于本目录的 `weights/`。数据和权重另行挂载时，分别修改 `DATASET_PATH` 和 `WEIGHTS`。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
MODEL_DIR="$PROJECT_ROOT/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10"
DATASET_PATH="$PROJECT_ROOT/dataset/cifar-10-batches-py"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$PROJECT_ROOT/env/zhangqiao/classification/zhangqiao-classification-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"

source "$CANN_ENV" &&
source "$ENV_DIR/bin/activate" &&
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)' &&
npu-smi info
```

执行冒烟和全量推理。入口在每次推理完成后自动调用 `classification/evaluate.py` 评分。

```bash
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1

python -B inference.py --data-root "$DATASET_PATH" --model-dir "$WEIGHTS" \
  --device npu:0 --runtime native --batch-size 32 --workers 4 --warmup 1 \
  --phase smoke --output-dir "$SMOKE_DIR"

python -B inference.py --data-root "$DATASET_PATH" --model-dir "$WEIGHTS" \
  --device npu:0 --runtime native --batch-size 32 --workers 4 --warmup 1 \
  --phase full --output-dir "$RUN_DIR"
```

每次运行使用模型 `result/` 下尚不存在的输出目录。评分器也可对已完成的推理结果独立运行：

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

## 无 AFS 的 Ascend 910B 推理复现

以下准备命令从 GitHub 检出的 `910b/` 目录执行。容器需要 Linux x86_64、Ascend 910B 驱动、CANN 8.5.0 和 Python 3.11.16。模型权重、数据和环境可能需要单独准备。

```bash
git clone --branch xu-group-910b-models --depth 1 \
  https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b

PROJECT_ROOT="$PWD"
MODEL_DIR="$PROJECT_ROOT/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10"
DATASET_PATH="$PROJECT_ROOT/dataset/cifar-10-batches-py"
WEIGHTS="$MODEL_DIR/weights"
ENV_DIR="$PROJECT_ROOT/env/zhangqiao/classification/zhangqiao-classification-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
```

### 1. 准备 CIFAR-10 测试数据

本模型读取 CIFAR-10 官方 Python 版 `test_batch` 和 `batches.meta`，并核对文件 SHA-256、类别顺序和 10,000 个测试样本。可从官方数据包准备：

```bash
mkdir -p "$PROJECT_ROOT/dataset"
curl -fL --retry 3 https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz \
  -o "$PROJECT_ROOT/dataset/cifar-10-python.tar.gz"
tar -xzf "$PROJECT_ROOT/dataset/cifar-10-python.tar.gz" -C "$PROJECT_ROOT/dataset"
cd "$DATASET_PATH"
sha256sum -c <<'CHECKSUMS'
f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831  test_batch
f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb  batches.meta
CHECKSUMS
cd "$PROJECT_ROOT"
```

### 2. 准备模型权重

从 [Hugging Face 模型仓库](https://huggingface.co/aaraki/vit-base-patch16-224-in21k-finetuned-cifar10) 准备以下文件到模型的 `weights/`。推理入口会核对清单及文件的 SHA-256。

```text
weights/
├── config.json
├── preprocessor_config.json
├── pytorch_model.bin
└── model_files.sha256
```

若代码检出中已有 `model_files.sha256`，在可访问模型仓库的环境下载缺失权重，并核对完整性：

```bash
mkdir -p "$WEIGHTS"
for file in config.json preprocessor_config.json pytorch_model.bin; do
  if [[ ! -s "$WEIGHTS/$file" ]]; then
    curl -fL --retry 3 \
      "https://huggingface.co/aaraki/vit-base-patch16-224-in21k-finetuned-cifar10/resolve/main/$file" \
      -o "$WEIGHTS/$file.part" &&
    mv "$WEIGHTS/$file.part" "$WEIGHTS/$file"
  fi
done
(
  cd "$WEIGHTS" &&
  sha256sum -c model_files.sha256
)
```

仓库文件后续发生变化时，需使用与 `model_files.sha256` 匹配的项目权重资产。

### 3. 创建或复用 Python 环境

复用已有环境时，参考 [环境说明](../../environment/README.md) 保留其共享基础环境，并设置 `ENV_DIR`。以下命令用于新建环境，包版本依据该模型的历史运行记录和分类组环境快照。完整快照 [zhangqiao-classification-910b.txt](../../environment/zhangqiao-classification-910b.txt) 包含服务器本地路径，迁移时需准备对应软件包。

```bash
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), sys.version'
mkdir -p "$(dirname "$ENV_DIR")"
python3.11 -m venv "$ENV_DIR"
source "$CANN_ENV" &&
source "$ENV_DIR/bin/activate" &&
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'torch-npu==2.7.1.post2' &&
python -m pip install \
  'transformers==4.47.0' 'numpy==2.1.3' 'pillow==11.0.0' \
  'scikit-learn==1.6.0' &&
python -m pip check &&
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

新建环境需能访问对应包源。安装包及 NPU 可用性以目标容器的检查结果为准。

### 4. 运行推理和评测

在已激活环境的 Bash 会话中执行：

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_DIR="$MODEL_DIR/result/smoke_$RUN_TAG"
RUN_DIR="$MODEL_DIR/result/full_$RUN_TAG"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1

python -B inference.py --data-root "$DATASET_PATH" --model-dir "$WEIGHTS" \
  --device npu:0 --runtime native --batch-size 32 --workers 4 --warmup 1 \
  --phase smoke --output-dir "$SMOKE_DIR"

python -B inference.py --data-root "$DATASET_PATH" --model-dir "$WEIGHTS" \
  --device npu:0 --runtime native --batch-size 32 --workers 4 --warmup 1 \
  --phase full --output-dir "$RUN_DIR"
```

两阶段均会自动执行统一分类评分。推理状态和评分汇总分别见对应目录的 `inference_output.json`、`evaluation_summary.json`。分类指标在 `standardized_classification/metrics.json`，`summary.json` 的 `timing.forward_ms_per_image` 为平均前向耗时，单位 ms/图。

## 文件改动和问题处理

- `inference.py` 使用本地权重、CIFAR-10 官方测试数据和 `npu:0` 执行分类，并通过 `inference/classification.py` 生成标准化评分数据。
- 权重校验清单是 `weights/model_files.sha256`。数据文件及标签顺序也会校验，数据或权重不匹配时推理停止。
- 历史全量记录位于 `result/run_910b_001/`，10,000 张图的 Top-1 accuracy 为 0.9791，Top-5 accuracy 为 1.0。新运行以各自结果目录中的指标为准。
- 固定推理配置为 batch size 32、workers 4、warmup 1。输出路径须位于本模型的 `result/`，且不得事先存在。

## 推理入口

- `--data-root`、`--model-dir` 分别指定数据和权重目录。
- `--phase smoke` 默认选取 10 张图。可以添加 `--limit 1` 执行单样本功能检查。
- `--phase full` 运行 10,000 张测试图，不能与 `--limit` 同时使用。
- `--validate-only` 执行资产和标签检查，入口仍会创建结果目录并随后调用评分器，适用于排查时查看输出。
- `--output-dir` 指定本模型 `result/` 下不存在的目录。推理结束后入口自动调用公共评分器。
