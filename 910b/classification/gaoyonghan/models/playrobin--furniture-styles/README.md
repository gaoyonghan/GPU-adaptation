# playrobin--furniture-styles 昇腾 910B 推理适配

本模型已在 Ascend 910B 完成冒烟推理、全量推理及统一分类评测。历史冒烟样本数为 10，全量样本数为 1047。模型和数据划分以以下记录为准。

- interior_3cls，dataset/interior_3cls · tonijhanel/my_interior_design_dataset test 中 3 个可对应类 (1047 images)，public_replacement，评测资格 `public_replacement`

## 复用 AFS 资产

复用 `npu-e07` 环境，映射见 [model_environment.csv](../../environment/model_environment.csv)，版本清单见 [e07.txt](../../environment/e07.txt)。CANN 使用 8.5.0。模型依赖见 [requirements.txt](requirements.txt) 和 [inference/environment.json](inference/environment.json)。

从模型目录运行。

```bash
cd /data/lijianxu/classification/gaoyonghan/models/playrobin--furniture-styles
```

本模型默认按模型相对位置解析数据，`DATA_ROOT` 不会覆盖内部路径；数据放在项目 `dataset/` 对应位置。 环境迁移要求见 [环境说明](../../environment/README.md)。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/playrobin--furniture-styles"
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
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/playrobin--furniture-styles"
ENV_DIR="$ENV_ROOT/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"

```

### 1. 准备评测数据

该模型的历史评测范围如下。

- interior_3cls，dataset/interior_3cls · tonijhanel/my_interior_design_dataset test 中 3 个可对应类 (1047 images)，public_replacement，评测资格 `public_replacement`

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
- 历史全量结果位于 `result/run_910b_008`，评测协议及结果信息见 [delivery_status.json](delivery_status.json)。

- 全量结果：评分样本数 `1047`，Top-1 accuracy `0.36771728748806115`，Macro F1 `0.1792364990689013`。

## 已知限制

- 模型为 5 类输出，评测集只覆盖可对应的 3 类（模型 class id 1/2/4）；prediction 是在这 3 类内 argmax 的结果，不是原生 5 类 Top-1。
- 模型 5 类输出中实际只激活 2 类：原生 argmax 为 modern(4) 960 张、Scandinavian(0) 87 张，bohemian(1)/coastal(2)/glamor(3) 从未胜出；被判为 Scandinavian 的 87 张在 3 个 GT 类上为 31/27/29，与按先验随机的期望 26.3/28.7/32.0 一致（±1.2 倍内），该分支无判别信息。
- 因评测集只覆盖模型 id 1/2/4，被判为 id 0 的 87 张在 3 类筛选后全部落入 id 4，故 prediction 全为 4；accuracy 36.77% 等于 id 4 的样本占比，balanced accuracy 33.33% 恰等于三类随机水平。该行不能作为模型有效性证据，只能作为「评测集与模型类别空间不匹配」的记录。
- 作者 52.4% 是 21 张验证集准确率（float32(11/21)），无统计意义，不作复现判定。
- 类别数少于 5，Top-5 不适用（`metric_status.top5_accuracy` = `not_applicable_fewer_than_five_classes`）。


## 推理入口

- 使用 `--phase smoke` 运行冒烟阶段，使用 `--phase full` 运行全量阶段。
- 全量命令通过 `--smoke-root` 指向本次冒烟结果。
- 推理参数以本页该模型的命令和 `python -B inference.py --help` 为准。
