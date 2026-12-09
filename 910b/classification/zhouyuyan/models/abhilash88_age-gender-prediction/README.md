# abhilash88_age-gender-prediction 昇腾 910B 推理适配

在 Ascend 910B2C 的 `npu:0` 完成 FairFace 0.25 validation 全量推理和统一分类评测，共 10,954 张图。模型的年龄和性别两个输出头均参与前向，评分使用性别标签。该数据集提供年龄分组，现有评测未计算精确年龄 MAE。

归档结果位于 `result/run_910b_001/`。模型入口会校验数据清单和权重，并在推理后调用项目公共评分器。

## 复用 AFS 资产

复用分类组环境 `zhouyuyan-910b`，环境映射见 [model_environment.csv](../../environment/model_environment.csv)，环境说明见 [README.md](../../environment/README.md)。记录的环境为 CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2 和 torchvision 0.22.1+cpu，完整依赖快照见 [zhouyuyan-910b.txt](../../environment/zhouyuyan-910b.txt)。

从模型目录运行：

```bash
cd /data/lijianxu/classification/zhouyuyan/models/abhilash88_age-gender-prediction
```

模型使用 `/data/lijianxu/dataset/FairFace025_validation`，其中包含 `images/`、`meta/source.json` 和 `meta/samples.json`。模型读取本目录的 `weights/`，入口不提供单独指定权重或结果根目录的参数。

```bash
PROJECT_ROOT="/data/lijianxu"
MODEL_DIR="$PROJECT_ROOT/classification/zhouyuyan/models/abhilash88_age-gender-prediction"
DATASET_PATH="$PROJECT_ROOT/dataset/FairFace025_validation"
ENV_DIR="$PROJECT_ROOT/env/zhouyuyan/classification/zhouyuyan-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"

source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
npu-smi info
```

先检查数据清单和权重。`--verify-only` 不执行 NPU 推理：

```bash
cd "$MODEL_DIR"
python -B inference.py --dataset "$DATASET_PATH" --verify-only
```

公共评分器由评测命令直接调用。

```bash

```

数据和权重校验通过后，在同一 Bash 会话执行单样本检查和全量推理。入口固定使用 batch size 8、workers 4 和 warmup 2。每次运行使用新的 `--run-name`，输出位于模型目录的 `result/`。

```bash
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_NAME="smoke_$RUN_TAG"
FULL_NAME="full_$RUN_TAG"

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
  --batch-size 8 --workers 4 --warmup 2 --limit 1 \
  --run-name "$SMOKE_NAME" --evaluate

python -B inference.py --dataset "$DATASET_PATH" --device npu:0 \
  --batch-size 8 --workers 4 --warmup 2 \
  --run-name "$FULL_NAME" --evaluate
```

`--evaluate` 在推理后调用公共评分器。省略 `--limit` 时使用全量 10,954 张图。若运行结果目录已存在，入口会拒绝覆盖。

## 无 AFS 的 Ascend 910B 推理复现

以下资源准备命令从 GitHub 检出的 `910b/` 顶层目录执行。容器需能访问已配置驱动的 Ascend 910B、CANN 8.5.0 和 Python 3.11。完整复现还需使用满足模型入口校验的 `classification/evaluate.py`。

```bash
git clone --branch xu-group-910b-models --depth 1 \
  https://github.com/gaoyonghan/GPU-adaptation.git
cd GPU-adaptation/910b

PROJECT_ROOT="$PWD"
MODEL_DIR="$PROJECT_ROOT/classification/zhouyuyan/models/abhilash88_age-gender-prediction"
DATASET_PATH="$PROJECT_ROOT/dataset/FairFace025_validation"
ENV_DIR="$PROJECT_ROOT/env/zhouyuyan/classification/zhouyuyan-910b"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
```

### 1. 准备 Python 环境

可按[环境说明](../../environment/README.md)复用已部署的环境。若需要新建环境，以下命令使用环境依赖快照。新环境安装尚需在目标容器验证，包源需要提供与系统和 CANN 兼容的 PyTorch 及 torch-npu 版本。

```bash
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 16), sys.version'
mkdir -p "$(dirname "$ENV_DIR")"
python3.11 -m venv "$ENV_DIR"
source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
python -m pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$PROJECT_ROOT/classification/zhouyuyan/environment/zhouyuyan-910b.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
```

### 2. 准备 FairFace 验证集

模型使用 `HuggingFaceM4/FairFace` 的 `0.25` 配置和 validation 划分，固定版本 `54d573cdb8b5af490ba8da9da2799628f6e5c496`。准备脚本下载并校验配置中指定的 Parquet，生成图片和标签清单。也可复用项目中已准备的数据目录。

```bash
python -B "$MODEL_DIR/inference/prepare_dataset.py" --dataset "$DATASET_PATH"
```

准备完成后应包含：

```text
dataset/FairFace025_validation/
├── images/
└── meta/
    ├── samples.json
    └── source.json
```

入口会检查 `meta/samples.json` 的 SHA-256 是否与 [npu_reference.json](npu_reference.json) 一致。数据准备脚本使用 `hf-mirror.com`，运行时需要访问该站点。

### 3. 准备模型权重

模型来源为 `abhilash88/age-gender-prediction`，固定版本 `197eea7efe525284e55f82d51368c43d18a7f5b2`。以下脚本下载并校验权重，同时生成 `source.json`。该脚本使用 `hf-mirror.com`。

```bash
python -B "$MODEL_DIR/inference/download_weights.py"
```

```text
classification/zhouyuyan/models/abhilash88_age-gender-prediction/weights/
├── config.json
├── preprocessor_config.json
├── pytorch_model.bin
└── source.json
```

权重哈希记录在 [npu_reference.json](npu_reference.json) 和 `weights/source.json`。推理使用本地权重和离线模式。

### 4. 运行推理和评测

在同一 Bash 会话加载 CANN、激活环境并检查输入：

```bash
source "$CANN_ENV"
source "$ENV_DIR/bin/activate"
cd "$MODEL_DIR"
python -B inference.py --dataset "$DATASET_PATH" --verify-only
```

数据和权重检查通过后，按“复用 AFS 资产”中的命令运行单样本和全量推理。`--run-name` 指定的结果位于 `$MODEL_DIR/result/`，`--evaluate` 调用公共评分器。也可对已完成的结果单独评分：

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" \
  --run-dir "$MODEL_DIR/result/run_910b_001"
```

该命令会在指定结果目录写入评分结果，应按需要选择可写的结果副本。

## 文件改动和问题处理

- `inference.py` 校验数据清单和权重，调用 `inference/run_pipeline.py` 执行推理与结果整理。
- `inference/model_config.json` 保存数据与权重的固定来源，`npu_reference.json` 保存参考运行参数和校验值。
- 模型使用外部匹配标签的 FairFace 验证集，Top-1 对应性别分类。年龄与性别两个原生输出头均执行，现有结果不包含精确年龄 MAE。
- 历史全量评测的 Top-1 accuracy 为 0.8668979368，balanced accuracy 为 0.8698592402，weighted F1 为 0.8668864713。Top-5 在该两类别评分中不适用。结果见 `result/run_910b_001/metrics.json`。
- `result/run_910b_001/forward_timing.json` 记录平均前向耗时 1.0453 ms/图，该数值由 batch size 8 的前向时间按图片数摊销。
- 数据清单和权重仍执行 SHA-256 校验，公共评分器不再受固定哈希拦截。

## 推理入口

- `--dataset` 指定准备好的 FairFace 数据目录。
- `--device` 指定设备，默认 `npu:0`。
- `--batch-size`、`--workers`、`--warmup` 必须与参考配置 `8`、`4`、`2` 一致。
- `--limit 1` 运行单样本检查，默认 `0` 表示全量。
- `--run-name` 指定 `result/` 下的新目录名，`--evaluate` 在推理后执行评分。
- `--verify-only` 只检查数据清单和权重，不执行推理。
