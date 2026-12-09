# wanglab__MedSAM2

## 模型与评测方案

输入心脏超声序列和初始掩码提示，输出跨帧传播的心脏结构掩码。 本项目验证的任务为 **医学视频/序列提示分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| CAMUS | `subgroup_testing` | 100 序列 |

使用测试名单中的 50 位患者，每位各有 2CH、4CH 两个视图。用舒张末期（ED）真值掩码提示，评测收缩末期（ES）预测。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/wanglab__MedSAM2
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="wanglab__MedSAM2"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/wanglab__MedSAM2"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-medsam2-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

复用已挂载的 `seg-medsam2-npu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import torch, torch_npu; x = torch.ones(1, device="npu:0"); print(torch.__version__, torch_npu.__version__, x.item())'
```

### 数据与权重

从模型目录读取 `weights/model.json` 和 `weights/weights/` 内的权重及处理器配置。评测使用 CAMUS 的 subgroup_testing 划分。数据根默认是 `../../../../dataset/segmentation`。独立挂载时将 `SEG_DATA_ROOT` 设为含有 `CAMUS/` 数据子目录的绝对路径。

在对应的数据子目录准备 `dataset_manifest.json`、`evaluation_samples.jsonl` 及其引用的文件。

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CAMUS --split subgroup_testing \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备，以及 `timing.json` 中的 `mean_forward_ms` 和样本数。迁移细节见 [npu_fit.md](npu_fit.md)。

### 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CAMUS --split subgroup_testing \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

全量结果中的指标见 `$RUN_DIR/results.json`，计时见 `$RUN_DIR/timing.json`，评测包位于 `$RUN_DIR/coco_bundle/`。

如需对已有评测包单独评分，在同一会话运行下面的命令。重新打开终端时，请先填写路径、激活环境，再将 `RUN_DIR` 指向对应的全量运行目录。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

### 5. 验收结果

| 文件 | 核对内容 |
| --- | --- |
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.mIoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/序列，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。 计时按原始序列或体积统计，导出的二维单元数可在 `timing.json` 的 `evaluated_2d_units` 核对。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/wanglab__MedSAM2"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-medsam2-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `CAMUS` 的 `subgroup_testing`，清单中共 100 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`CAMUS/`

```text
CAMUS/
  dataset_manifest.json
  evaluation_samples.jsonl
  database_nifti/patient0027/
  database_nifti/patient0047/
  database_nifti/patient0051/
  database_nifti/patient0052/
  database_nifti/patient0187/
  database_nifti/patient0189/
  database_nifti/patient0191/
  database_nifti/patient0194/
  database_nifti/patient0197/
  database_nifti/patient0199/
  database_nifti/patient0201/
  database_nifti/patient0208/
  database_nifti/patient0213/
  database_nifti/patient0214/
  database_nifti/patient0215/
  database_nifti/patient0217/
  database_nifti/patient0218/
  database_nifti/patient0219/
  database_nifti/patient0220/
  database_nifti/patient0221/
  database_nifti/patient0223/
  database_nifti/patient0224/
  database_nifti/patient0225/
  database_nifti/patient0226/
  database_nifti/patient0227/
  database_nifti/patient0228/
  database_nifti/patient0231/
  database_nifti/patient0234/
  database_nifti/patient0237/
  database_nifti/patient0238/
  database_nifti/patient0239/
  database_nifti/patient0240/
  database_nifti/patient0241/
  database_nifti/patient0242/
  database_nifti/patient0243/
  database_nifti/patient0246/
  database_nifti/patient0248/
  database_nifti/patient0251/
  database_nifti/patient0252/
  database_nifti/patient0254/
  database_nifti/patient0258/
  database_nifti/patient0260/
  database_nifti/patient0261/
  database_nifti/patient0262/
  database_nifti/patient0263/
  database_nifti/patient0266/
  database_nifti/patient0269/
  database_nifti/patient0273/
  database_nifti/patient0275/
  database_nifti/patient0276/
```

CAMUS 数据获取条件见 [CAMUS 官方页面](https://www.creatis.insa-lyon.fr/Challenge/camus/)。本协议使用 `subgroup_testing` 的 100 个心脏视图，包括序列和 ED/ES 标注。需按上述结构准备 NIfTI 文件与冻结索引。


将上述目录中的文件准备完成后，执行以下命令核对原始文件并生成该评测划分的索引。已有清单时可跳至后面的检查。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYINDEX'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'CAMUS'
entries = [
    ('patient0027_2CH', 'subgroup_testing', [('database_nifti/patient0027/patient0027_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0027/patient0027_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0027/patient0027_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0027/patient0027_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0027/patient0027_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0027/patient0027_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0027_4CH', 'subgroup_testing', [('database_nifti/patient0027/patient0027_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0027/patient0027_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0027/patient0027_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0027/patient0027_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0027/patient0027_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0027/patient0027_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0047_2CH', 'subgroup_testing', [('database_nifti/patient0047/patient0047_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0047/patient0047_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0047/patient0047_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0047/patient0047_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0047/patient0047_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0047/patient0047_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0047_4CH', 'subgroup_testing', [('database_nifti/patient0047/patient0047_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0047/patient0047_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0047/patient0047_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0047/patient0047_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0047/patient0047_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0047/patient0047_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0051_2CH', 'subgroup_testing', [('database_nifti/patient0051/patient0051_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0051/patient0051_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0051/patient0051_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0051/patient0051_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0051/patient0051_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0051/patient0051_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0051_4CH', 'subgroup_testing', [('database_nifti/patient0051/patient0051_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0051/patient0051_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0051/patient0051_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0051/patient0051_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0051/patient0051_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0051/patient0051_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0052_2CH', 'subgroup_testing', [('database_nifti/patient0052/patient0052_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0052/patient0052_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0052/patient0052_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0052/patient0052_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0052/patient0052_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0052/patient0052_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0052_4CH', 'subgroup_testing', [('database_nifti/patient0052/patient0052_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0052/patient0052_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0052/patient0052_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0052/patient0052_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0052/patient0052_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0052/patient0052_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0187_2CH', 'subgroup_testing', [('database_nifti/patient0187/patient0187_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0187/patient0187_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0187/patient0187_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0187/patient0187_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0187/patient0187_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0187/patient0187_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0187_4CH', 'subgroup_testing', [('database_nifti/patient0187/patient0187_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0187/patient0187_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0187/patient0187_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0187/patient0187_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0187/patient0187_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0187/patient0187_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0189_2CH', 'subgroup_testing', [('database_nifti/patient0189/patient0189_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0189/patient0189_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0189/patient0189_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0189/patient0189_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0189/patient0189_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0189/patient0189_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0189_4CH', 'subgroup_testing', [('database_nifti/patient0189/patient0189_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0189/patient0189_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0189/patient0189_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0189/patient0189_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0189/patient0189_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0189/patient0189_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0191_2CH', 'subgroup_testing', [('database_nifti/patient0191/patient0191_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0191/patient0191_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0191/patient0191_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0191/patient0191_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0191/patient0191_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0191/patient0191_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0191_4CH', 'subgroup_testing', [('database_nifti/patient0191/patient0191_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0191/patient0191_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0191/patient0191_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0191/patient0191_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0191/patient0191_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0191/patient0191_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0194_2CH', 'subgroup_testing', [('database_nifti/patient0194/patient0194_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0194/patient0194_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0194/patient0194_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0194/patient0194_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0194/patient0194_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0194/patient0194_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0194_4CH', 'subgroup_testing', [('database_nifti/patient0194/patient0194_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0194/patient0194_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0194/patient0194_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0194/patient0194_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0194/patient0194_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0194/patient0194_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0197_2CH', 'subgroup_testing', [('database_nifti/patient0197/patient0197_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0197/patient0197_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0197/patient0197_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0197/patient0197_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0197/patient0197_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0197/patient0197_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0197_4CH', 'subgroup_testing', [('database_nifti/patient0197/patient0197_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0197/patient0197_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0197/patient0197_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0197/patient0197_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0197/patient0197_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0197/patient0197_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0199_2CH', 'subgroup_testing', [('database_nifti/patient0199/patient0199_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0199/patient0199_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0199/patient0199_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0199/patient0199_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0199/patient0199_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0199/patient0199_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0199_4CH', 'subgroup_testing', [('database_nifti/patient0199/patient0199_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0199/patient0199_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0199/patient0199_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0199/patient0199_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0199/patient0199_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0199/patient0199_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0201_2CH', 'subgroup_testing', [('database_nifti/patient0201/patient0201_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0201/patient0201_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0201/patient0201_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0201/patient0201_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0201/patient0201_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0201/patient0201_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0201_4CH', 'subgroup_testing', [('database_nifti/patient0201/patient0201_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0201/patient0201_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0201/patient0201_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0201/patient0201_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0201/patient0201_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0201/patient0201_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0208_2CH', 'subgroup_testing', [('database_nifti/patient0208/patient0208_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0208/patient0208_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0208/patient0208_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0208/patient0208_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0208/patient0208_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0208/patient0208_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0208_4CH', 'subgroup_testing', [('database_nifti/patient0208/patient0208_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0208/patient0208_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0208/patient0208_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0208/patient0208_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0208/patient0208_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0208/patient0208_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0213_2CH', 'subgroup_testing', [('database_nifti/patient0213/patient0213_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0213/patient0213_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0213/patient0213_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0213/patient0213_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0213/patient0213_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0213/patient0213_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0213_4CH', 'subgroup_testing', [('database_nifti/patient0213/patient0213_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0213/patient0213_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0213/patient0213_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0213/patient0213_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0213/patient0213_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0213/patient0213_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0214_2CH', 'subgroup_testing', [('database_nifti/patient0214/patient0214_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0214/patient0214_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0214/patient0214_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0214/patient0214_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0214/patient0214_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0214/patient0214_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0214_4CH', 'subgroup_testing', [('database_nifti/patient0214/patient0214_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0214/patient0214_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0214/patient0214_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0214/patient0214_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0214/patient0214_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0214/patient0214_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0215_2CH', 'subgroup_testing', [('database_nifti/patient0215/patient0215_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0215/patient0215_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0215/patient0215_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0215/patient0215_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0215/patient0215_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0215/patient0215_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0215_4CH', 'subgroup_testing', [('database_nifti/patient0215/patient0215_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0215/patient0215_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0215/patient0215_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0215/patient0215_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0215/patient0215_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0215/patient0215_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0217_2CH', 'subgroup_testing', [('database_nifti/patient0217/patient0217_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0217/patient0217_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0217/patient0217_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0217/patient0217_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0217/patient0217_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0217/patient0217_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0217_4CH', 'subgroup_testing', [('database_nifti/patient0217/patient0217_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0217/patient0217_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0217/patient0217_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0217/patient0217_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0217/patient0217_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0217/patient0217_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0218_2CH', 'subgroup_testing', [('database_nifti/patient0218/patient0218_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0218/patient0218_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0218/patient0218_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0218/patient0218_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0218/patient0218_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0218/patient0218_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0218_4CH', 'subgroup_testing', [('database_nifti/patient0218/patient0218_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0218/patient0218_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0218/patient0218_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0218/patient0218_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0218/patient0218_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0218/patient0218_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0219_2CH', 'subgroup_testing', [('database_nifti/patient0219/patient0219_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0219/patient0219_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0219/patient0219_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0219/patient0219_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0219/patient0219_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0219/patient0219_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0219_4CH', 'subgroup_testing', [('database_nifti/patient0219/patient0219_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0219/patient0219_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0219/patient0219_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0219/patient0219_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0219/patient0219_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0219/patient0219_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0220_2CH', 'subgroup_testing', [('database_nifti/patient0220/patient0220_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0220/patient0220_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0220/patient0220_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0220/patient0220_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0220/patient0220_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0220/patient0220_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0220_4CH', 'subgroup_testing', [('database_nifti/patient0220/patient0220_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0220/patient0220_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0220/patient0220_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0220/patient0220_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0220/patient0220_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0220/patient0220_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0221_2CH', 'subgroup_testing', [('database_nifti/patient0221/patient0221_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0221/patient0221_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0221/patient0221_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0221/patient0221_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0221/patient0221_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0221/patient0221_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0221_4CH', 'subgroup_testing', [('database_nifti/patient0221/patient0221_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0221/patient0221_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0221/patient0221_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0221/patient0221_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0221/patient0221_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0221/patient0221_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0223_2CH', 'subgroup_testing', [('database_nifti/patient0223/patient0223_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0223/patient0223_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0223/patient0223_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0223/patient0223_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0223/patient0223_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0223/patient0223_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0223_4CH', 'subgroup_testing', [('database_nifti/patient0223/patient0223_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0223/patient0223_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0223/patient0223_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0223/patient0223_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0223/patient0223_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0223/patient0223_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0224_2CH', 'subgroup_testing', [('database_nifti/patient0224/patient0224_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0224/patient0224_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0224/patient0224_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0224/patient0224_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0224/patient0224_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0224/patient0224_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0224_4CH', 'subgroup_testing', [('database_nifti/patient0224/patient0224_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0224/patient0224_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0224/patient0224_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0224/patient0224_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0224/patient0224_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0224/patient0224_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0225_2CH', 'subgroup_testing', [('database_nifti/patient0225/patient0225_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0225/patient0225_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0225/patient0225_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0225/patient0225_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0225/patient0225_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0225/patient0225_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0225_4CH', 'subgroup_testing', [('database_nifti/patient0225/patient0225_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0225/patient0225_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0225/patient0225_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0225/patient0225_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0225/patient0225_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0225/patient0225_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0226_2CH', 'subgroup_testing', [('database_nifti/patient0226/patient0226_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0226/patient0226_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0226/patient0226_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0226/patient0226_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0226/patient0226_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0226/patient0226_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0226_4CH', 'subgroup_testing', [('database_nifti/patient0226/patient0226_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0226/patient0226_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0226/patient0226_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0226/patient0226_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0226/patient0226_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0226/patient0226_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0227_2CH', 'subgroup_testing', [('database_nifti/patient0227/patient0227_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0227/patient0227_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0227/patient0227_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0227/patient0227_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0227/patient0227_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0227/patient0227_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0227_4CH', 'subgroup_testing', [('database_nifti/patient0227/patient0227_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0227/patient0227_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0227/patient0227_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0227/patient0227_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0227/patient0227_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0227/patient0227_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0228_2CH', 'subgroup_testing', [('database_nifti/patient0228/patient0228_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0228/patient0228_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0228/patient0228_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0228/patient0228_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0228/patient0228_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0228/patient0228_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0228_4CH', 'subgroup_testing', [('database_nifti/patient0228/patient0228_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0228/patient0228_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0228/patient0228_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0228/patient0228_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0228/patient0228_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0228/patient0228_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0231_2CH', 'subgroup_testing', [('database_nifti/patient0231/patient0231_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0231/patient0231_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0231/patient0231_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0231/patient0231_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0231/patient0231_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0231/patient0231_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0231_4CH', 'subgroup_testing', [('database_nifti/patient0231/patient0231_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0231/patient0231_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0231/patient0231_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0231/patient0231_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0231/patient0231_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0231/patient0231_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0234_2CH', 'subgroup_testing', [('database_nifti/patient0234/patient0234_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0234/patient0234_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0234/patient0234_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0234/patient0234_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0234/patient0234_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0234/patient0234_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0234_4CH', 'subgroup_testing', [('database_nifti/patient0234/patient0234_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0234/patient0234_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0234/patient0234_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0234/patient0234_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0234/patient0234_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0234/patient0234_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0237_2CH', 'subgroup_testing', [('database_nifti/patient0237/patient0237_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0237/patient0237_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0237/patient0237_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0237/patient0237_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0237/patient0237_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0237/patient0237_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0237_4CH', 'subgroup_testing', [('database_nifti/patient0237/patient0237_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0237/patient0237_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0237/patient0237_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0237/patient0237_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0237/patient0237_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0237/patient0237_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0238_2CH', 'subgroup_testing', [('database_nifti/patient0238/patient0238_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0238/patient0238_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0238/patient0238_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0238/patient0238_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0238/patient0238_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0238/patient0238_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0238_4CH', 'subgroup_testing', [('database_nifti/patient0238/patient0238_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0238/patient0238_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0238/patient0238_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0238/patient0238_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0238/patient0238_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0238/patient0238_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0239_2CH', 'subgroup_testing', [('database_nifti/patient0239/patient0239_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0239/patient0239_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0239/patient0239_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0239/patient0239_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0239/patient0239_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0239/patient0239_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0239_4CH', 'subgroup_testing', [('database_nifti/patient0239/patient0239_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0239/patient0239_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0239/patient0239_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0239/patient0239_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0239/patient0239_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0239/patient0239_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0240_2CH', 'subgroup_testing', [('database_nifti/patient0240/patient0240_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0240/patient0240_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0240/patient0240_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0240/patient0240_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0240/patient0240_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0240/patient0240_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0240_4CH', 'subgroup_testing', [('database_nifti/patient0240/patient0240_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0240/patient0240_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0240/patient0240_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0240/patient0240_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0240/patient0240_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0240/patient0240_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0241_2CH', 'subgroup_testing', [('database_nifti/patient0241/patient0241_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0241/patient0241_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0241/patient0241_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0241/patient0241_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0241/patient0241_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0241/patient0241_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0241_4CH', 'subgroup_testing', [('database_nifti/patient0241/patient0241_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0241/patient0241_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0241/patient0241_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0241/patient0241_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0241/patient0241_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0241/patient0241_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0242_2CH', 'subgroup_testing', [('database_nifti/patient0242/patient0242_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0242/patient0242_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0242/patient0242_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0242/patient0242_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0242/patient0242_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0242/patient0242_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0242_4CH', 'subgroup_testing', [('database_nifti/patient0242/patient0242_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0242/patient0242_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0242/patient0242_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0242/patient0242_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0242/patient0242_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0242/patient0242_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0243_2CH', 'subgroup_testing', [('database_nifti/patient0243/patient0243_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0243/patient0243_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0243/patient0243_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0243/patient0243_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0243/patient0243_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0243/patient0243_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0243_4CH', 'subgroup_testing', [('database_nifti/patient0243/patient0243_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0243/patient0243_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0243/patient0243_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0243/patient0243_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0243/patient0243_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0243/patient0243_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0246_2CH', 'subgroup_testing', [('database_nifti/patient0246/patient0246_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0246/patient0246_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0246/patient0246_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0246/patient0246_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0246/patient0246_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0246/patient0246_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0246_4CH', 'subgroup_testing', [('database_nifti/patient0246/patient0246_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0246/patient0246_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0246/patient0246_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0246/patient0246_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0246/patient0246_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0246/patient0246_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0248_2CH', 'subgroup_testing', [('database_nifti/patient0248/patient0248_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0248/patient0248_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0248/patient0248_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0248/patient0248_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0248/patient0248_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0248/patient0248_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0248_4CH', 'subgroup_testing', [('database_nifti/patient0248/patient0248_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0248/patient0248_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0248/patient0248_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0248/patient0248_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0248/patient0248_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0248/patient0248_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0251_2CH', 'subgroup_testing', [('database_nifti/patient0251/patient0251_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0251/patient0251_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0251/patient0251_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0251/patient0251_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0251/patient0251_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0251/patient0251_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0251_4CH', 'subgroup_testing', [('database_nifti/patient0251/patient0251_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0251/patient0251_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0251/patient0251_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0251/patient0251_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0251/patient0251_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0251/patient0251_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0252_2CH', 'subgroup_testing', [('database_nifti/patient0252/patient0252_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0252/patient0252_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0252/patient0252_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0252/patient0252_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0252/patient0252_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0252/patient0252_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0252_4CH', 'subgroup_testing', [('database_nifti/patient0252/patient0252_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0252/patient0252_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0252/patient0252_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0252/patient0252_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0252/patient0252_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0252/patient0252_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0254_2CH', 'subgroup_testing', [('database_nifti/patient0254/patient0254_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0254/patient0254_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0254/patient0254_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0254/patient0254_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0254/patient0254_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0254/patient0254_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0254_4CH', 'subgroup_testing', [('database_nifti/patient0254/patient0254_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0254/patient0254_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0254/patient0254_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0254/patient0254_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0254/patient0254_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0254/patient0254_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0258_2CH', 'subgroup_testing', [('database_nifti/patient0258/patient0258_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0258/patient0258_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0258/patient0258_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0258/patient0258_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0258/patient0258_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0258/patient0258_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0258_4CH', 'subgroup_testing', [('database_nifti/patient0258/patient0258_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0258/patient0258_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0258/patient0258_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0258/patient0258_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0258/patient0258_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0258/patient0258_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0260_2CH', 'subgroup_testing', [('database_nifti/patient0260/patient0260_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0260/patient0260_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0260/patient0260_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0260/patient0260_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0260/patient0260_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0260/patient0260_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0260_4CH', 'subgroup_testing', [('database_nifti/patient0260/patient0260_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0260/patient0260_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0260/patient0260_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0260/patient0260_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0260/patient0260_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0260/patient0260_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0261_2CH', 'subgroup_testing', [('database_nifti/patient0261/patient0261_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0261/patient0261_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0261/patient0261_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0261/patient0261_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0261/patient0261_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0261/patient0261_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0261_4CH', 'subgroup_testing', [('database_nifti/patient0261/patient0261_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0261/patient0261_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0261/patient0261_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0261/patient0261_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0261/patient0261_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0261/patient0261_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0262_2CH', 'subgroup_testing', [('database_nifti/patient0262/patient0262_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0262/patient0262_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0262/patient0262_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0262/patient0262_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0262/patient0262_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0262/patient0262_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0262_4CH', 'subgroup_testing', [('database_nifti/patient0262/patient0262_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0262/patient0262_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0262/patient0262_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0262/patient0262_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0262/patient0262_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0262/patient0262_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0263_2CH', 'subgroup_testing', [('database_nifti/patient0263/patient0263_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0263/patient0263_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0263/patient0263_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0263/patient0263_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0263/patient0263_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0263/patient0263_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0263_4CH', 'subgroup_testing', [('database_nifti/patient0263/patient0263_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0263/patient0263_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0263/patient0263_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0263/patient0263_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0263/patient0263_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0263/patient0263_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0266_2CH', 'subgroup_testing', [('database_nifti/patient0266/patient0266_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0266/patient0266_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0266/patient0266_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0266/patient0266_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0266/patient0266_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0266/patient0266_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0266_4CH', 'subgroup_testing', [('database_nifti/patient0266/patient0266_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0266/patient0266_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0266/patient0266_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0266/patient0266_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0266/patient0266_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0266/patient0266_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0269_2CH', 'subgroup_testing', [('database_nifti/patient0269/patient0269_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0269/patient0269_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0269/patient0269_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0269/patient0269_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0269/patient0269_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0269/patient0269_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0269_4CH', 'subgroup_testing', [('database_nifti/patient0269/patient0269_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0269/patient0269_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0269/patient0269_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0269/patient0269_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0269/patient0269_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0269/patient0269_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0273_2CH', 'subgroup_testing', [('database_nifti/patient0273/patient0273_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0273/patient0273_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0273/patient0273_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0273/patient0273_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0273/patient0273_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0273/patient0273_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0273_4CH', 'subgroup_testing', [('database_nifti/patient0273/patient0273_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0273/patient0273_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0273/patient0273_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0273/patient0273_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0273/patient0273_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0273/patient0273_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0275_2CH', 'subgroup_testing', [('database_nifti/patient0275/patient0275_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0275/patient0275_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0275/patient0275_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0275/patient0275_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0275/patient0275_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0275/patient0275_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0275_4CH', 'subgroup_testing', [('database_nifti/patient0275/patient0275_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0275/patient0275_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0275/patient0275_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0275/patient0275_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0275/patient0275_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0275/patient0275_4CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0276_2CH', 'subgroup_testing', [('database_nifti/patient0276/patient0276_2CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0276/patient0276_2CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0276/patient0276_2CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0276/patient0276_2CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0276/patient0276_2CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0276/patient0276_2CH_ES_gt.nii.gz', 'es_mask')]),
    ('patient0276_4CH', 'subgroup_testing', [('database_nifti/patient0276/patient0276_4CH_half_sequence.nii.gz', 'image_sequence'), ('database_nifti/patient0276/patient0276_4CH_half_sequence_gt.nii.gz', 'mask_sequence'), ('database_nifti/patient0276/patient0276_4CH_ED.nii.gz', 'ed_image'), ('database_nifti/patient0276/patient0276_4CH_ED_gt.nii.gz', 'ed_mask'), ('database_nifti/patient0276/patient0276_4CH_ES.nii.gz', 'es_image'), ('database_nifti/patient0276/patient0276_4CH_ES_gt.nii.gz', 'es_mask')])
]
rows = []
for sample_id, split, files in entries:
    rows.append({'sample_id': f'{split}:{sample_id}', 'source_sample_id': sample_id,
                 'split': split, 'assets': [{'path': path, 'role': role} for path, role in files], 'metadata': {}})
digest = hashlib.sha256()
for row in sorted(rows, key=lambda x: x['source_sample_id']):
    for asset in row['assets']:
        path = asset['path']
        checksum = hashlib.sha256((root / path).read_bytes()).hexdigest()
        digest.update(f"{path} {checksum}\n".encode())
assert digest.hexdigest() == '1243aec835538d5b3d7a269f62d94f87b4951a4fb9ee82be8fb1e0058d394ab3', '数据文件与项目评测集不一致'
sample_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
counts = {split: sum(row['split'] == split for row in rows) for split in sorted({row['split'] for row in rows})}
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'CAMUS', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': count} for split, count in counts.items()],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('CAMUS', len(rows), 'samples verified')
PYINDEX
```

已有数据运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['CAMUS']:
    directory = root / name
    manifest = json.loads((directory / 'dataset_manifest.json').read_text())
    sample_file = directory / 'evaluation_samples.jsonl'
    sample_bytes = sample_file.read_bytes()
    expected = manifest.get('sample_manifest_sha256')
    if expected:
        assert hashlib.sha256(sample_bytes).hexdigest() == expected, name
    rows = [json.loads(line) for line in sample_bytes.decode().splitlines() if line.strip()]
    assert len(rows) == manifest['sample_count'], name
    missing = [asset['path'] for row in rows for asset in row['assets'] if not (directory / asset['path']).is_file()]
    assert not missing, (name, missing[:10])
    archives = {}
    for row in rows:
        for asset in row['assets']:
            if asset.get('archive_member'):
                archive_path = directory / asset['path']
                if archive_path not in archives:
                    with tarfile.open(archive_path) as archive:
                        archives[archive_path] = set(archive.getnames())
                assert asset['archive_member'] in archives[archive_path], asset
    print(name, len(rows), 'samples, referenced files present')
PYDATA
```

### 2. 创建或激活共享环境

本模型使用 `seg-medsam2-npu`，环境路径为 `$ENV_DIR`，共享范围为 `wanglab__MedSAM2`。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

若 `$ENV_DIR/bin/activate` 存在，先激活并检查。检查通过后直接复用。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source "$ENV_DIR/bin/activate"
python --version
python -m pip check
MODEL_DIR="$MODEL_DIR" python - <<'PYVERS'
import os
import sys
from importlib.metadata import version
from pathlib import Path
assert sys.version_info[:2] == (3, 11)
for line in (Path(os.environ["MODEL_DIR"]) / "requirements-npu.txt").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "==" in line:
        name, expected = line.split("==", 1)
        actual = version(name)
        assert actual == expected, (name, actual, expected)
        print(name, actual)
PYVERS
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

首次创建时从 `910b/` 根目录执行以下命令，安装完成后执行上面的版本与设备检查。现有环境检查失败时，在移走旧环境后重建。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
python3.11 -m venv --copies "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'torch-npu==2.7.1.post2' \
  -r "$PWD/segmentation/qiuchuangxin/Model/wanglab__MedSAM2/requirements-npu.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

模型文件来自 [wanglab/MedSAM2](https://huggingface.co/wanglab/MedSAM2)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/MedSAM2_US_Heart.pt`

```bash
WEIGHT="$MODEL_DIR/weights/weights/MedSAM2_US_Heart.pt"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.MedSAM2_US_Heart.pt.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_US_Heart.pt' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

```text
weights/
  model.json  (783 bytes)
  runtime_dependencies.json  (718 bytes)
  test-code/source/MedSAM2-main/LICENSE  (11357 bytes)
  test-code/source/MedSAM2-main/sam2/configs/efficientmedsam_s_512_FLARE_RECIST.yaml  (11453 bytes)
  test-code/source/MedSAM2-main/sam2/configs/efficientmedsam_ti_512_FLARE_RECIST.yaml  (11680 bytes)
  test-code/source/MedSAM2-main/sam2/configs/efficienttam_ti_512.yaml  (3860 bytes)
  test-code/source/MedSAM2-main/sam2/configs/sam2.1_hiera_t512.yaml  (3854 bytes)
  test-code/source/MedSAM2-main/sam2/configs/sam2.1_hiera_tiny512_FLARE_RECIST.yaml  (11153 bytes)
  test-code/source/MedSAM2-main/sam2/configs/sam2.1_hiera_tiny_finetune512.yaml  (13348 bytes)
  weights/MedSAM2_US_Heart.pt  (156041079 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CAMUS --split subgroup_testing \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CAMUS --split subgroup_testing \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
