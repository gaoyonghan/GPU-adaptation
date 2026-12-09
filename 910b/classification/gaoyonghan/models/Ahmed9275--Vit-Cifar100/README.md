# Ahmed9275--Vit-Cifar100 昇腾 910B 推理适配

在 Ascend 910B 的 `npu:0` 完成 CIFAR-100 test 全量推理和统一分类评测，共 10,000 张图。使用模型目录中的本地 Vision Transformer 检查点。冒烟阶段固定抽取 10 张图。本模型目录提供推理入口，不包含训练入口。

## 复用 AFS 资产

以下示例中假设AFS资产挂载在`/data`.该模型复用分类组环境 `npu-e07`，映射见 `../../environment/model_environment.csv`，环境说明见 `../../environment/README.md`。环境版本为 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2。模型依赖版本记录在 `requirements.txt` 和 `inference/environment.json`。

从模型目录运行：

```bash
cd /data/lijianxu/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100
```

数据索引位于 `inference/indices/195.jsonl`，数据文件按模型目录解析到：

```text
/data/lijianxu/dataset/datasets_171_200/cifar100/raw/cifar100/test-00000-of-00001.parquet
```

复制或移动项目后，保留 `classification/`、`dataset/` 和 `env/` 的相对目录布局。若环境另行挂载，按 `../../environment/README.md` 设置 `ENV_DIR`。模型索引中的数据文件路径是相对于模型目录解析的，数据集须放在上述相对位置。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100"
ENV_DIR="$PROJECT_ROOT/env/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
RESULT_ROOT="$MODEL_DIR/result"
SMOKE_DIR="$RESULT_ROOT/smoke_$RUN_TAG"
RUN_DIR="$RESULT_ROOT/full_$RUN_TAG"

source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
npu-smi info
```

执行冒烟推理并评分，再执行全量推理和评分：

```bash
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --phase smoke --output-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$SMOKE_DIR"

python -B inference.py --phase full --output-root "$RUN_DIR" --smoke-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

每次运行使用新的输出目录。入口会拒绝覆盖已有结果目录。

## 无 AFS 的 Ascend 910B 推理复现

以下准备命令从 GitHub 检出的 `910b/` 目录执行。容器需要 Linux x86_64、Ascend 910B 驱动、CANN 8.5.0 和 Python 3.11.16。服务器上的共享环境与数据资产若不随代码发布，应另行准备并按下文路径放置。

```bash
git clone --branch xu-group-910b-models --depth 1 \
  https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b

PROJECT_ROOT="$PWD"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100"
ENV_DIR="$PROJECT_ROOT/env/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
```

### 1. 准备 CIFAR-100 测试数据

数据文件为项目整理后的 Parquet，索引包含 10,000 个官方 test 样本。将已验证的数据文件放到固定相对路径：

```bash
dataset_file="$PROJECT_ROOT/dataset/datasets_171_200/cifar100/raw/cifar100/test-00000-of-00001.parquet"
mkdir -p "$(dirname "$dataset_file")"
test -s "$dataset_file"
```

模型按 `inference/indices/195.jsonl` 中的固定索引读取 Parquet。请把项目评测数据资产中的同一文件复制或挂载到该位置，不能用其他 CIFAR-100 划分代替。

### 2. 准备模型权重

本模型使用随模型资产保存的本地检查点，不在推理时访问 Hugging Face。将经过项目校验的 `weights/` 文件放在模型目录下，至少包括：

```text
classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/weights/
├── config.json
├── eval_results.json
├── preprocessor_config.json
├── pytorch_model.bin
└── weight_verification.json
```

检查必需文件：

```bash
test -s "$MODEL_DIR/weights/config.json"
test -s "$MODEL_DIR/weights/preprocessor_config.json"
test -s "$MODEL_DIR/weights/pytorch_model.bin"
test -s "$MODEL_DIR/weights/weight_verification.json"
```

权重校验信息位于 `weights/weight_verification.json`。该推理入口按本地文件离线运行，缺少或校验不通过时会停止。

### 3. 创建或复用 Python 环境

本模型的验证环境使用 Python 3.11.16、PyTorch 2.7.1+cpu 和 torch-npu 2.7.1.post2。已有迁移修复环境时直接复用，并按环境说明保留其共享基础环境目录。

创建新环境时，以下命令从 `910b/` 执行：

```bash
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), sys.version'
mkdir -p "$(dirname "$ENV_DIR")"
python3.11 -m venv "$ENV_DIR"
source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$MODEL_DIR/requirements.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

`requirements.txt` 是本模型的最小依赖清单。分类组完整环境版本见 `classification/gaoyonghan/environment/e07.txt`；环境复用和迁移说明见 `classification/gaoyonghan/environment/README.md`。

### 4. 运行推理和评测

在已激活环境的 Bash 会话中执行。冒烟阶段抽取 10 张图，全量阶段处理 CIFAR-100 test 的全部 10,000 张图。每次运行请指定未创建过的输出目录。

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
RESULT_ROOT="$MODEL_DIR/result"
SMOKE_DIR="$RESULT_ROOT/smoke_$RUN_TAG"
RUN_DIR="$RESULT_ROOT/full_$RUN_TAG"

cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python -B inference.py --phase smoke --output-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$SMOKE_DIR"

python -B inference.py --phase full --output-root "$RUN_DIR" --smoke-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

推理和评分状态分别记录在结果目录的 `inference_output.json` 和 `evaluation_summary.json`。分类指标见对应标准化结果分支的 `metrics.json`。

## 文件改动和问题处理

- `inference.py` 调用本模型的 `inference/run_model.py`，将模型结果整理为统一分类评测格式。
- 模型使用本地检查点和固定数据索引，推理脚本启用 Hugging Face 离线模式。路径、权重和数据文件需按模型资产布局提供。
- `requirements.txt` 和 `inference/environment.json` 记录本模型推理所需依赖；环境映射见 `../../environment/model_environment.csv`。
- 910B 已完成 CIFAR-100 test 全量评测。归档结果位于 `result/run_910b_001/`，记录 Top-1 accuracy 为 0.8984，Top-5 accuracy 为 0.9865。

## 推理入口

- `--phase smoke` 执行固定 10 张图的冒烟推理。
- `--phase full` 执行全量推理；使用 `--smoke-root` 指定已完成的独立冒烟结果目录。
- `--show-command` 打印实际展开的原生命令，不启动推理。
- `--prepare-only` 根据已有原生推理结果生成统一评测输出，不重新运行模型。
- 结果目录已有 `inference_output.json` 时，入口拒绝覆盖。重新运行时请指定新的 `--output-root`。
