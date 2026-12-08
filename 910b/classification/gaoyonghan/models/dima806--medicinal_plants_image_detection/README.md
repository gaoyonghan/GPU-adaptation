# dima806--medicinal_plants_image_detection · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="dima806--medicinal_plants_image_detection"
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
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$MODEL_DIR/result/run_910b_001"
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
- 全量 [run_910b_001](result/run_910b_001) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)
- 入口配置 [entrypoint.json](inference/entrypoint.json) · 路径配置 [paths.json](paths.json) · 交付状态 [delivery_status.json](delivery_status.json)

- 评测资格 `selected_proxy_scope`，dataset/indian_170 · med.zip 中 46 个可对应类目录, 每簇 ≤80 张 (3680 images)，same_domain_sample。

## 已知限制

- 模型为 52 类输出，其中 6 对同物异名（Curry/Curry_Leaf、Pappaya/Papaya、Doddpathre/Doddapatre、Tulsi/Tulasi、Gauva/Guava、Bhrami/Brahmi）合并为 46 簇；prediction 是簇内 logsumexp 后的簇号，不是原生 52 类索引。
- 评测集自建：从 med.zip 的 169 个类目录中取模型能对上的 46 个，每簇抽样不超过 80 张，与训练集同源、可能重叠，高分属合理范围。
- 作者 99.62% 为 Kaggle 私有切分（6012 张），公开 zip 无法还原，不作复现判定。
- `predictions.jsonl` 保存原生 Top-5 与对应分数（`topk` / `topk_scores`），Top-5 accuracy 由 evaluate.py 直接统计，未重建 logits。
