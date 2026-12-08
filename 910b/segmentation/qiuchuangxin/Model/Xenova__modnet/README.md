# Xenova__modnet

## 模型与评测方案

输入人像图像，预测前景透明度。本项目对 alpha 输出阈值化后评估前景区域。 本项目验证的任务为 **人像alpha抠图**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| PPM-100 | `public_eval_100` | 100 图像 |

使用已封装的全部 100 张公开图像及 JPEG alpha 标注，保持原长宽比预处理。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `segmentation/`、`dataset/` 和 `env/` 的项目根目录。三者一起挂载时，只需修改这一项；数据或环境单独挂载时，再修改对应变量。`CANN_ENV` 指向容器实际的 CANN 初始化脚本。以下步骤在同一个 Bash 会话执行。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="Xenova__modnet"
MODEL_DIR="$PROJECT_ROOT/segmentation/qiuchuangxin/Model/$MODEL"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-keras-cpu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

## 2. 加载并激活环境

复用已挂载的 `seg-keras-cpu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import acl; print("ACL import OK")'
```

### 模型资产

原始权重为 `weights/weights/onnx/model.onnx`。按原预处理保留长宽比，短边设为 512，再将两边向下对齐到 32 的倍数。运行时从同目录选择对应的 `modnet_HxW.om`。

每种尺寸使用 CANN 8.5.0 的 ATC 单独编译。下例对应冒烟样本，其余尺寸按同样方式替换高和宽。ATC 使用容器中与 CANN 兼容的编译环境。

```bash
cd "$MODEL_DIR"
atc --framework=5 --model=weights/weights/onnx/model.onnx \
  --output=weights/weights/onnx/modnet_736x512 \
  --input_shape="input:1,3,736,512" --soc_version=Ascend910B2C
```

## 3. 单样本推理与评分

在模型目录执行。数据根可通过 `SEG_DATA_ROOT` 覆盖。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset PPM-100 --split public_eval_100 \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

评分见 `results.json`。前向耗时为同步 ACL 图执行时间，见 `timing.json`。适配细节见 [npu_fit.md](npu_fit.md)。

## 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset PPM-100 --split public_eval_100 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

全量结果中的指标见 `$RUN_DIR/results.json`，计时见 `$RUN_DIR/timing.json`，评测包位于 `$RUN_DIR/coco_bundle/`。

如需对已有评测包单独评分，在同一会话运行下面的命令。重新打开终端时，请先填写路径、激活环境，再将 `RUN_DIR` 指向对应的全量运行目录。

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

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。 IoU 和区域 AP 衡量阈值化掩码，连续 alpha 的误差指标需按其对应协议另行计算。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 6. 可选：新建环境

没有可复用环境时，可按以下依赖安装步骤准备新环境。wheel 需要匹配容器架构、Python、框架与 CANN，并包含传递依赖。已有环境的运行记录不代表已经验证了干净容器中的完整安装流程。

准备带 ACL Python 绑定的 CANN 8.5.0 容器和适配 Python 3.11 的 wheel。在模型目录执行。

```bash
cd "$MODEL_DIR"
source "$CANN_ENV"
python3.11 -m venv ~/.venvs/seg-onnx-acl
source ~/.venvs/seg-onnx-acl/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-npu.txt
```

安装后执行第 2 节的运行时自检，再运行单样本检查。后续会话复用新环境时，将 `ENV_DIR` 改为新环境的实际路径。
