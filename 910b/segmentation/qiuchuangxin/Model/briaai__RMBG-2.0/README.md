# briaai__RMBG-2.0

## 模型与评测方案

输入图像，输出目标前景区域。 本项目验证的任务为 **前景/背景分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| DIS5K | `DIS-TE1` · `DIS-TE2` · `DIS-TE3` · `DIS-TE4` | 2,000 图像 |

使用下表指定的公开划分。DIS-VD 是 470 张验证图，DIS-TE 是四个各 500 张的测试子集。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `segmentation/`、`dataset/` 和 `env/` 的项目根目录。三者一起挂载时，只需修改这一项；数据或环境单独挂载时，再修改对应变量。`CANN_ENV` 指向容器实际的 CANN 初始化脚本。以下步骤在同一个 Bash 会话执行。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="briaai__RMBG-2.0"
MODEL_DIR="$PROJECT_ROOT/segmentation/qiuchuangxin/Model/$MODEL"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

## 2. 加载并激活环境

复用已挂载的 `seg-pytorch-npu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import torch, torch_npu; x = torch.ones(1, device="npu:0"); print(torch.__version__, torch_npu.__version__, x.item())'
```

### 数据与权重

权重和运行配置位于模型内的 `weights/`。数据默认从模型目录的 `../../../../dataset/segmentation` 读取。沿用数据子目录的 `dataset_manifest.json`、`evaluation_samples.jsonl` 和所引用的图像及标注。

一张 DIS-TE1 图像。评测配置覆盖 DIS-TE1 至 DIS-TE4。

## 3. 单样本推理与评分

在模型目录运行。若数据独立挂载，将 `SEG_DATA_ROOT` 设为实际分割数据根的绝对路径。以下命令运行同一个模型的 NPU 推理、评测包导出和 CPU 评分，输出到新的独立目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K --split DIS-TE1 \
  --limit 1 --warmup 0 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备以及 `timing.json` 的前向耗时和样本单位。迁移细节见 [npu_fit.md](npu_fit.md)。

## 4. 全量推理与评分

激活上文指定的环境后，在本模型目录执行。DIS5K 的 DIS-TE1 到 DIS-TE4 各有 500 张图。这条命令将四个划分共 2,000 张图纳入同一次运行，生成一份合并评分，使用所列四个测试划分的完整数据范围。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K \
  --split DIS-TE1 --split DIS-TE2 --split DIS-TE3 --split DIS-TE4 \
  --warmup 0 --result-dir "$RUN_DIR"
```

| 参数 | 作用 |
| --- | --- |
| `--stage full` | 依次执行推理、评测包导出和评分。 |
| `--device npu:0 --precision fp32` | 在容器内的逻辑卡 0 上使用 FP32 推理。 |
| `--dataset-root`、`--dataset DIS5K` | 指定分割数据根目录及其下的 DIS5K。数据挂载在其他位置时可设置 `SEG_DATA_ROOT`。 |
| 四个 `--split` | 选中全部 DIS-TE 测试子集。省略 `--limit` 时处理所选划分的全部样本。 |
| `--warmup 0` | 跳过额外的预热推理。 |
| `--result-dir "$RUN_DIR"` | 将产物写入本次创建的独立运行目录。 |

如需对已有评测包重新评分，将 `RUN_DIR` 指向对应的全量运行目录，在模型目录执行。单独评分的结果写入 `$RUN_DIR/evaluated_results.json`。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

## 5. 验收结果

| 文件 | 核对内容 |
| --- | --- |
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.IoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 6. 可选：新建环境

没有可复用环境时，可按以下依赖安装步骤准备新环境。wheel 需要匹配容器架构、Python、框架与 CANN，并包含传递依赖。已有环境的运行记录不代表已经验证了干净容器中的完整安装流程。

使用已配置昇腾驱动和兼容 CANN Toolkit 的 910B 容器，准备 Python 3.11（现有环境为 3.11.16）。将 `WHEELHOUSE` 设为本容器可访问的 wheel 目录，包含目标架构和 Python 版本对应的 PyTorch、torch-npu、模型依赖及其传递依赖。若清单固定了 `torchvision==0.22.1+cpu`，也要准备对应的 CPU wheel。选择一个新路径作为 `SEG_ENV`，避免复用上一节的环境路径。模型依赖见 [requirements-npu.txt](requirements-npu.txt)。

```bash
cd "$MODEL_DIR"
CANN_ENV="$CANN_ENV"
source "$CANN_ENV"
: "${WHEELHOUSE:?请设置 wheelhouse 的绝对路径}"
SEG_ENV="${SEG_ENV:-$HOME/.venvs/segmentation-npu}"
python3.11 -m venv "$SEG_ENV"
source "$SEG_ENV/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" \
  "torch==2.7.1+cpu" "torch-npu==2.7.1.post2" -r requirements-npu.txt
python -m pip check
```

安装后执行第 2 节的运行时自检，再运行单样本检查。后续会话复用新环境时，将 `ENV_DIR` 改为新环境的实际路径。
