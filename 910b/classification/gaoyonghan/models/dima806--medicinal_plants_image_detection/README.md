# dima806--medicinal_plants_image_detection 昇腾 910B 推理适配

本模型已在 Ascend 910B 完成冒烟推理、全量推理及统一分类评测。历史冒烟样本数为 12，全量样本数为 3680。模型和数据划分以以下记录为准。

- indian_medicinal，dataset/indian_170 · med.zip 中 46 个可对应类目录, 每簇 ≤80 张 (3680 images)，same_domain_sample，评测资格 `selected_proxy_scope`

## 复用 AFS 资产

复用 `npu-e07` 环境，映射见 [model_environment.csv](../../environment/model_environment.csv)，版本清单见 [e07.txt](../../environment/e07.txt)。CANN 使用 8.5.0。模型依赖见 [requirements.txt](requirements.txt) 和 [inference/environment.json](inference/environment.json)。

从模型目录运行。

```bash
cd /data/lijianxu/classification/gaoyonghan/models/dima806--medicinal_plants_image_detection
```

本模型默认按模型相对位置解析数据，`DATA_ROOT` 不会覆盖内部路径；数据放在项目 `dataset/` 对应位置。 环境迁移要求见 [环境说明](../../environment/README.md)。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/dima806--medicinal_plants_image_detection"
ENV_DIR="$ENV_ROOT/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
RESULT_ROOT="$MODEL_DIR/result"
SMOKE_DIR="$RESULT_ROOT/smoke_$RUN_TAG"
RUN_DIR="$RESULT_ROOT/full_$RUN_TAG"

source "$CANN_ENV" && source "$ENV_DIR/bin/activate"
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
npu-smi info
```

先运行冒烟推理并评分，再执行全量推理与评分。每次使用独立的结果目录。

```bash
mkdir -p "$RESULT_ROOT"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python -B inference.py --phase smoke --output-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$SMOKE_DIR"
python -B inference.py --phase full --output-root "$RUN_DIR" --smoke-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

## 无 AFS 的 Ascend 910B 推理复现

以下准备步骤从 GitHub 检出的 `910b/` 目录执行。需要支持 Ascend 910B 的驱动、CANN 8.5.0、Python 3.11 和模型对应环境。数据、权重及已安装环境需要单独准备。

```bash
cd /path/to/GPU-adaptation/910b
PROJECT_ROOT="$PWD"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/dima806--medicinal_plants_image_detection"
ENV_DIR="$ENV_ROOT/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"

```

### 1. 准备评测数据

该模型的历史评测范围如下。

- indian_medicinal，dataset/indian_170 · med.zip 中 46 个可对应类目录, 每簇 ≤80 张 (3680 images)，same_domain_sample，评测资格 `selected_proxy_scope`

数据根目录按 [paths.json](paths.json) 设置。本模型默认按模型相对位置解析数据，`DATA_ROOT` 不会覆盖内部路径；数据放在项目 `dataset/` 对应位置。 复制或挂载项目中与该记录一致的数据和索引；数据划分、标签口径需保持一致。

- 详细数据文件及路径由模型入口配置、运行记录和数据索引确定。

详细运行资产和评分分支见 [delivery_status.json](delivery_status.json)、[inference/entrypoint.json](inference/entrypoint.json)。

### 2. 准备模型权重

按原始目录结构准备该模型的权重及配置。

- `weights`，完整文件及配置以该目录和 `paths.json` 为准。

本地路径配置见 [paths.json](paths.json)。若模型依赖额外的源码或模型组件，按入口配置及模型原生实现准备。

### 3. 创建或复用 Python 环境

优先复用已有 `npu-e07` 环境，并按 [环境说明](../../environment/README.md) 保留共享基础环境的相对布局。新建环境时，可从该模型依赖清单开始安装。软件包获取方式及版本兼容性以 CANN 环境和依赖清单为准。

```bash
mkdir -p "$(dirname "$ENV_DIR")"
python3.11 -m venv "$ENV_DIR"
source "$CANN_ENV" && source "$ENV_DIR/bin/activate"
python -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$MODEL_DIR/requirements.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
```

完整已记录环境包版本见 [e07.txt](../../environment/e07.txt)。环境安装后需实际验证，部分模型还需额外的共享资源或依赖。

### 4. 运行推理和评测

在同一 Bash 会话中激活环境后运行。

```bash
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
RESULT_ROOT="$MODEL_DIR/result"
SMOKE_DIR="$RESULT_ROOT/smoke_$RUN_TAG"
RUN_DIR="$RESULT_ROOT/full_$RUN_TAG"
mkdir -p "$RESULT_ROOT"
cd "$MODEL_DIR"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python -B inference.py --phase smoke --output-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$SMOKE_DIR"
python -B inference.py --phase full --output-root "$RUN_DIR" --smoke-root "$SMOKE_DIR"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

结果目录中的 `inference_output.json` 和 `evaluation_summary.json` 分别记录推理和评分状态，评分分支中的 `metrics.json` 记录指标。冒烟结果用于检查运行链路。

## 文件改动和问题处理

- `inference.py` 是推理与标准化输出入口，`classification/evaluate.py` 是分类公共评分入口。
- [paths.json](paths.json) 记录数据和权重路径，[inference/entrypoint.json](inference/entrypoint.json) 记录模型入口配置。
- 历史全量结果位于 `result/run_910b_001`，评测协议及结果信息见 [delivery_status.json](delivery_status.json)。

- 全量结果：评分样本数 `3680`，Top-1 accuracy `0.8616847826086956`，Top-5 accuracy `0.89375`，Macro F1 `0.8616326348061102`。

## 已知限制

- 模型为 52 类输出，其中 6 对同物异名（Curry/Curry_Leaf、Pappaya/Papaya、Doddpathre/Doddapatre、Tulsi/Tulasi、Gauva/Guava、Bhrami/Brahmi）合并为 46 簇；prediction 是簇内 logsumexp 后的簇号，不是原生 52 类索引。
- 评测集自建：从 med.zip 的 169 个类目录中取模型能对上的 46 个，每簇抽样不超过 80 张，与训练集同源、可能重叠，高分属合理范围。
- 作者 99.62% 为 Kaggle 私有切分（6012 张），公开 zip 无法还原，不作复现判定。
- `predictions.jsonl` 保存原生 Top-5 与对应分数（`topk` / `topk_scores`），Top-5 accuracy 由 evaluate.py 直接统计，未重建 logits。


## 推理入口

- 使用 `--phase smoke` 运行冒烟阶段，使用 `--phase full` 运行全量阶段。
- 全量命令通过 `--smoke-root` 指向本次冒烟结果。
- 推理参数以本页该模型的命令和 `python -B inference.py --help` 为准。
