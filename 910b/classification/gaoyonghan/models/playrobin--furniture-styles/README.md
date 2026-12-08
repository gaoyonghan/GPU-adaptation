# playrobin--furniture-styles · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="playrobin--furniture-styles"
MODEL_DIR="$PROJECT_ROOT/classification/gaoyonghan/models/$MODEL"
ENV_DIR="$ENV_ROOT/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
RUN_TAG="$(date +%Y%m%d_%H%M%S)_${RANDOM}"
SMOKE_DIR="$RESULT_ROOT/smoke_$RUN_TAG"
RUN_DIR="$RESULT_ROOT/full_$RUN_TAG"
```

`CANN_ENV` 指向当前容器的 CANN 初始化脚本；已有环境直接复用，不需要解包或重新安装。环境及其共享基础环境须保留项目内的相对布局，详见环境说明。

## 2. 加载并激活环境

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

## 3. 推理

保留原入口的冒烟、全量两阶段和原有设备参数。先完成冒烟，再把该次冒烟目录显式传给全量阶段；每次运行使用新目录，每张卡同时运行一个模型。

```bash
mkdir -p "$RESULT_ROOT"
cd "$MODEL_DIR" &&
  python -B inference.py --phase smoke --output-root "$SMOKE_DIR" &&
  python -B inference.py --phase full --output-root "$RUN_DIR" --smoke-root "$SMOKE_DIR"
```

本入口按模型位置解析默认数据目录，使用项目内的 `dataset/`；上面的 `DATA_ROOT` 不会覆盖此入口内部的数据配置。数据单独挂载时先检查 [路径配置](paths.json)，请勿套用其他模型的参数。

## 4. 评分

对 `$RUN_DIR` 中的推理结果评分。在同一个 Bash 会话继续执行。

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

如需对已归档的全量结果重新评分，执行以下命令：

```bash
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$MODEL_DIR/result/run_910b_008"
```

## 5. 验收与已归档记录

检查新运行目录中的 `inference_output.json`、`evaluation_summary.json`；各评分分支的 `metrics.json` 给出对应指标。推理计时文件及指标口径沿用 [NPU 适配记录](NPU_ADAPTATION.md)，不要把冒烟分数作为全量结果。

### 数据、权重与环境

- 权重根目录 `weights`。
- 共享数据根目录 `$DATA_ROOT`。模型对应数据与索引见 [NPU 适配记录](NPU_ADAPTATION.md)。
- 依赖见 [requirements.txt](requirements.txt) 和 [inference/environment.json](inference/environment.json)，环境激活与归档见 [环境说明](../../environment/README.md)。

### 历史适配状态

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

- 冒烟 [run_smoke](result/run_smoke) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_008](result/run_910b_008) · [evaluation_summary.json](result/run_910b_008/evaluation_summary.json)
- 入口配置 [entrypoint.json](inference/entrypoint.json) · 路径配置 [paths.json](paths.json) · 交付状态 [delivery_status.json](delivery_status.json)

- 评测资格 `public_replacement`，dataset/interior_3cls · tonijhanel/my_interior_design_dataset test 中 3 个可对应类 (1047 images)。

## 已知限制

- 模型为 5 类输出，评测集只覆盖可对应的 3 类（模型 class id 1/2/4）；prediction 是在这 3 类内 argmax 的结果，不是原生 5 类 Top-1。
- 模型 5 类输出中实际只激活 2 类：原生 argmax 为 modern(4) 960 张、Scandinavian(0) 87 张，bohemian(1)/coastal(2)/glamor(3) 从未胜出；被判为 Scandinavian 的 87 张在 3 个 GT 类上为 31/27/29，与按先验随机的期望 26.3/28.7/32.0 一致（±1.2 倍内），该分支无判别信息。
- 因评测集只覆盖模型 id 1/2/4，被判为 id 0 的 87 张在 3 类筛选后全部落入 id 4，故 prediction 全为 4；accuracy 36.77% 等于 id 4 的样本占比，balanced accuracy 33.33% 恰等于三类随机水平。该行不能作为模型有效性证据，只能作为「评测集与模型类别空间不匹配」的记录。
- 作者 52.4% 是 21 张验证集准确率（float32(11/21)），无统计意义，不作复现判定。
- 类别数少于 5，Top-5 不适用（`metric_status.top5_accuracy` = `not_applicable_fewer_than_five_classes`）。
