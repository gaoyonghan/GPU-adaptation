# SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net

## 模型与评测方案

输入全景牙科 X 光片，输出牙齿区域的二值掩码。 本项目验证的任务为 **2D牙齿二值分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| Teeth | `author_fixed_holdout` | 11 图像 |

沿用发布 checkpoint 的固定划分，选择原图编号 106 到 116，用其灰度标注评估二值掩码。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `segmentation/`、`dataset/` 和 `env/` 的项目根目录。三者一起挂载时，只需修改这一项；数据或环境单独挂载时，再修改对应变量。`CANN_ENV` 指向容器实际的 CANN 初始化脚本。以下步骤在同一个 Bash 会话执行。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net"
MODEL_DIR="$PROJECT_ROOT/segmentation/qiuchuangxin/Model/$MODEL"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-keras-cpu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

## 2. 加载并激活环境

复用已挂载的 `seg-keras-cpu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

TensorFlow 在 CPU 上预处理，CANN ACL 使用已编译的 OM 在 910B 上执行模型。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import tensorflow, tf_keras, acl; print("TensorFlow", tensorflow.__version__, "ACL import OK")'
```

### 数据与权重

本地权重为 `weights/weights`。数据使用 Teeth 的 test 划分。数据目录应包括评测清单及其引用的图像和原始灰度标注。

### Ascend 模型资产

推理使用 `weights/weights/teeth.om`。该文件由原始 TensorFlow SavedModel以 FP32、固定输入 `1×512×512×1` 编译。已有 OM 时直接运行。需要重新生成时，在模型目录执行以下命令。ATC 需要与 CANN 匹配的编译环境。本次服务器使用 CANN 8.5.0 和系统 Python 3.10，后者通过 `PYTHONPATH` 找到编译所需的 NumPy 等依赖。可按当前容器调整该路径。

```bash
cd "$MODEL_DIR"
BUILD_DIR="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=-1 python tools/export_frozen_graph.py weights/weights "$BUILD_DIR"
source "$CANN_ENV"
ATC_SITE="${ATC_SITE:-$ENV_ROOT/shared/npu-m04-feature5/lib/python3.10/site-packages}"
PATH="/usr/bin:$PATH" PYTHONPATH="$ATC_SITE${PYTHONPATH:+:$PYTHONPATH}" atc \
  --framework=3 --model="$BUILD_DIR/teeth.pb" --output="$BUILD_DIR/teeth" \
  --soc_version=Ascend910B2C --precision_mode=force_fp32
cp "$BUILD_DIR/teeth.om" weights/weights/
```

## 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备，以及 `timing.json` 中的 `mean_forward_ms` 和样本数。迁移细节见 [npu_fit.md](npu_fit.md)。

使用 `--device cpu` 可运行原始 TensorFlow SavedModel作为基线。NPU 前向耗时统计同步执行的 `acl.mdl.execute`，输入输出拷贝单独发生在计时区间外。

## 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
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

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 6. 可选：新建环境

没有可复用环境时，可按以下依赖安装步骤准备新环境。wheel 需要匹配容器架构、Python、框架与 CANN，并包含传递依赖。已有环境的运行记录不代表已经验证了干净容器中的完整安装流程。

新建环境时准备 Python 3.11 和与目标架构匹配的 wheel，将 WHEELHOUSE 指向 wheel 目录。在模型目录执行。

```bash
cd "$MODEL_DIR"
: "${WHEELHOUSE:?请设置 wheelhouse 的绝对路径}"
SEG_ENV="${SEG_ENV:-$HOME/.venvs/seg-keras-cpu}"
python3.11 -m venv "$SEG_ENV"
source "$SEG_ENV/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-npu.txt
python -m pip install --no-index --find-links "$WHEELHOUSE" --no-deps tf-keras==2.21.0
python -c "import tensorflow, tf_keras; print(tensorflow.__version__, tf_keras.__version__)"
```

`tf-keras` 声明依赖 `tensorflow` 包名。这里使用经过验证的 `tensorflow-cpu` 提供运行时，单独安装 `tf-keras` 避免引入第二套 TensorFlow。

通过本节新建环境时，NPU 推理前还需在当前会话加载 CANN 初始化脚本。CANN 安装在其他位置时，使用实际路径。

```bash
cd "$MODEL_DIR"
source "$CANN_ENV"
```

安装后执行第 2 节的运行时自检，再运行单样本检查。后续会话复用新环境时，将 `ENV_DIR` 改为新环境的实际路径。
