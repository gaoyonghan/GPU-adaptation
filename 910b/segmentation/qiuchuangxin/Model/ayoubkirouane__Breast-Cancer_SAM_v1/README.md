# ayoubkirouane__Breast-Cancer_SAM_v1

## 模型与评测方案

输入乳腺超声图像和目标框提示，输出病灶区域。 本项目验证的任务为 **医学框提示分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| BUSI | `Val` | 194 图像 |

使用外部乳腺超声 BUSI Val 的全部图像和标注，输入框由标注掩码生成。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/ayoubkirouane__Breast-Cancer_SAM_v1
```

### 1. 设置路径

以下步骤在同一个 Bash 会话执行。命令在本模型目录运行。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="ayoubkirouane__Breast-Cancer_SAM_v1"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/ayoubkirouane__Breast-Cancer_SAM_v1"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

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

一张 BUSI Val 图像，按既有协议使用真值框及固定随机种子的框扩展。

### 3. 单样本推理与评分

在模型目录运行。若数据独立挂载，将 `SEG_DATA_ROOT` 设为实际分割数据根的绝对路径。以下命令运行同一个模型的 NPU 推理、评测包导出和 CPU 评分，输出到新的独立目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset BUSI --split Val \
  --limit 1 --warmup 0 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备以及 `timing.json` 的前向耗时和样本单位。迁移细节见 [npu_fit.md](npu_fit.md)。

### 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset BUSI --split Val \
  --warmup 0 --result-dir "$RUN_DIR"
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
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.IoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。


## 无 AFS 的 Ascend 910B 推理复现

先进入从 GitHub 检出的仓库 `910b/` 根目录。以下所有命令均从该目录执行，并在同一个 Bash 会话中保留变量和环境。

```bash
cd /path/to/GPU-adaptation/910b
ROOT="$PWD"
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/ayoubkirouane__Breast-Cancer_SAM_v1"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
```

### 1. 下载数据集

本模型使用乳腺超声图像数据集 **Breast Ultrasound Images Dataset（BUSI）**。请打开 [BUSI 下载页面](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)，按页面要求登录并手动下载图像与掩码。解压后将评测图像放入 `910b/dataset/segmentation/BUSI/Val/Image/`，对应掩码放入 `910b/dataset/segmentation/BUSI/Val/Mask/`，文件名按下面的清单保留。可先创建目标目录。

```bash
mkdir -p "$SEG_DATA_ROOT/BUSI/Val/Image" "$SEG_DATA_ROOT/BUSI/Val/Mask"
```

本协议使用 194 对图像和掩码，模型使用真值掩码生成框提示，并以种子 42 随机扩展框。项目原有 194 样本划分的生成方法尚未确认，需取得与下方文件清单和校验值一致的已整理数据，才能按当前协议评分。

```text
dataset/segmentation/BUSI/
├── dataset_manifest.json
├── evaluation_samples.jsonl
└── Val/
    ├── Image/*.png
    └── Mask/*_mask.png
```


将上述目录中的文件准备完成后，执行以下命令核对原始文件并生成该评测划分的索引。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYINDEX'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'BUSI'
entries = [
    ('benign (100)', 'Val', [('Val/Image/benign (100).png', 'image'), ('Val/Mask/benign (100)_mask.png', 'mask')]),
    ('benign (102)', 'Val', [('Val/Image/benign (102).png', 'image'), ('Val/Mask/benign (102)_mask.png', 'mask')]),
    ('benign (104)', 'Val', [('Val/Image/benign (104).png', 'image'), ('Val/Mask/benign (104)_mask.png', 'mask')]),
    ('benign (105)', 'Val', [('Val/Image/benign (105).png', 'image'), ('Val/Mask/benign (105)_mask.png', 'mask')]),
    ('benign (108)', 'Val', [('Val/Image/benign (108).png', 'image'), ('Val/Mask/benign (108)_mask.png', 'mask')]),
    ('benign (109)', 'Val', [('Val/Image/benign (109).png', 'image'), ('Val/Mask/benign (109)_mask.png', 'mask')]),
    ('benign (111)', 'Val', [('Val/Image/benign (111).png', 'image'), ('Val/Mask/benign (111)_mask.png', 'mask')]),
    ('benign (117)', 'Val', [('Val/Image/benign (117).png', 'image'), ('Val/Mask/benign (117)_mask.png', 'mask')]),
    ('benign (118)', 'Val', [('Val/Image/benign (118).png', 'image'), ('Val/Mask/benign (118)_mask.png', 'mask')]),
    ('benign (122)', 'Val', [('Val/Image/benign (122).png', 'image'), ('Val/Mask/benign (122)_mask.png', 'mask')]),
    ('benign (127)', 'Val', [('Val/Image/benign (127).png', 'image'), ('Val/Mask/benign (127)_mask.png', 'mask')]),
    ('benign (13)', 'Val', [('Val/Image/benign (13).png', 'image'), ('Val/Mask/benign (13)_mask.png', 'mask')]),
    ('benign (132)', 'Val', [('Val/Image/benign (132).png', 'image'), ('Val/Mask/benign (132)_mask.png', 'mask')]),
    ('benign (133)', 'Val', [('Val/Image/benign (133).png', 'image'), ('Val/Mask/benign (133)_mask.png', 'mask')]),
    ('benign (136)', 'Val', [('Val/Image/benign (136).png', 'image'), ('Val/Mask/benign (136)_mask.png', 'mask')]),
    ('benign (14)', 'Val', [('Val/Image/benign (14).png', 'image'), ('Val/Mask/benign (14)_mask.png', 'mask')]),
    ('benign (144)', 'Val', [('Val/Image/benign (144).png', 'image'), ('Val/Mask/benign (144)_mask.png', 'mask')]),
    ('benign (147)', 'Val', [('Val/Image/benign (147).png', 'image'), ('Val/Mask/benign (147)_mask.png', 'mask')]),
    ('benign (149)', 'Val', [('Val/Image/benign (149).png', 'image'), ('Val/Mask/benign (149)_mask.png', 'mask')]),
    ('benign (152)', 'Val', [('Val/Image/benign (152).png', 'image'), ('Val/Mask/benign (152)_mask.png', 'mask')]),
    ('benign (154)', 'Val', [('Val/Image/benign (154).png', 'image'), ('Val/Mask/benign (154)_mask.png', 'mask')]),
    ('benign (157)', 'Val', [('Val/Image/benign (157).png', 'image'), ('Val/Mask/benign (157)_mask.png', 'mask')]),
    ('benign (158)', 'Val', [('Val/Image/benign (158).png', 'image'), ('Val/Mask/benign (158)_mask.png', 'mask')]),
    ('benign (159)', 'Val', [('Val/Image/benign (159).png', 'image'), ('Val/Mask/benign (159)_mask.png', 'mask')]),
    ('benign (160)', 'Val', [('Val/Image/benign (160).png', 'image'), ('Val/Mask/benign (160)_mask.png', 'mask')]),
    ('benign (161)', 'Val', [('Val/Image/benign (161).png', 'image'), ('Val/Mask/benign (161)_mask.png', 'mask')]),
    ('benign (164)', 'Val', [('Val/Image/benign (164).png', 'image'), ('Val/Mask/benign (164)_mask.png', 'mask')]),
    ('benign (166)', 'Val', [('Val/Image/benign (166).png', 'image'), ('Val/Mask/benign (166)_mask.png', 'mask')]),
    ('benign (167)', 'Val', [('Val/Image/benign (167).png', 'image'), ('Val/Mask/benign (167)_mask.png', 'mask')]),
    ('benign (168)', 'Val', [('Val/Image/benign (168).png', 'image'), ('Val/Mask/benign (168)_mask.png', 'mask')]),
    ('benign (169)', 'Val', [('Val/Image/benign (169).png', 'image'), ('Val/Mask/benign (169)_mask.png', 'mask')]),
    ('benign (176)', 'Val', [('Val/Image/benign (176).png', 'image'), ('Val/Mask/benign (176)_mask.png', 'mask')]),
    ('benign (179)', 'Val', [('Val/Image/benign (179).png', 'image'), ('Val/Mask/benign (179)_mask.png', 'mask')]),
    ('benign (18)', 'Val', [('Val/Image/benign (18).png', 'image'), ('Val/Mask/benign (18)_mask.png', 'mask')]),
    ('benign (182)', 'Val', [('Val/Image/benign (182).png', 'image'), ('Val/Mask/benign (182)_mask.png', 'mask')]),
    ('benign (183)', 'Val', [('Val/Image/benign (183).png', 'image'), ('Val/Mask/benign (183)_mask.png', 'mask')]),
    ('benign (184)', 'Val', [('Val/Image/benign (184).png', 'image'), ('Val/Mask/benign (184)_mask.png', 'mask')]),
    ('benign (186)', 'Val', [('Val/Image/benign (186).png', 'image'), ('Val/Mask/benign (186)_mask.png', 'mask')]),
    ('benign (19)', 'Val', [('Val/Image/benign (19).png', 'image'), ('Val/Mask/benign (19)_mask.png', 'mask')]),
    ('benign (195)', 'Val', [('Val/Image/benign (195).png', 'image'), ('Val/Mask/benign (195)_mask.png', 'mask')]),
    ('benign (198)', 'Val', [('Val/Image/benign (198).png', 'image'), ('Val/Mask/benign (198)_mask.png', 'mask')]),
    ('benign (207)', 'Val', [('Val/Image/benign (207).png', 'image'), ('Val/Mask/benign (207)_mask.png', 'mask')]),
    ('benign (213)', 'Val', [('Val/Image/benign (213).png', 'image'), ('Val/Mask/benign (213)_mask.png', 'mask')]),
    ('benign (215)', 'Val', [('Val/Image/benign (215).png', 'image'), ('Val/Mask/benign (215)_mask.png', 'mask')]),
    ('benign (216)', 'Val', [('Val/Image/benign (216).png', 'image'), ('Val/Mask/benign (216)_mask.png', 'mask')]),
    ('benign (219)', 'Val', [('Val/Image/benign (219).png', 'image'), ('Val/Mask/benign (219)_mask.png', 'mask')]),
    ('benign (224)', 'Val', [('Val/Image/benign (224).png', 'image'), ('Val/Mask/benign (224)_mask.png', 'mask')]),
    ('benign (228)', 'Val', [('Val/Image/benign (228).png', 'image'), ('Val/Mask/benign (228)_mask.png', 'mask')]),
    ('benign (229)', 'Val', [('Val/Image/benign (229).png', 'image'), ('Val/Mask/benign (229)_mask.png', 'mask')]),
    ('benign (23)', 'Val', [('Val/Image/benign (23).png', 'image'), ('Val/Mask/benign (23)_mask.png', 'mask')]),
    ('benign (233)', 'Val', [('Val/Image/benign (233).png', 'image'), ('Val/Mask/benign (233)_mask.png', 'mask')]),
    ('benign (235)', 'Val', [('Val/Image/benign (235).png', 'image'), ('Val/Mask/benign (235)_mask.png', 'mask')]),
    ('benign (237)', 'Val', [('Val/Image/benign (237).png', 'image'), ('Val/Mask/benign (237)_mask.png', 'mask')]),
    ('benign (238)', 'Val', [('Val/Image/benign (238).png', 'image'), ('Val/Mask/benign (238)_mask.png', 'mask')]),
    ('benign (24)', 'Val', [('Val/Image/benign (24).png', 'image'), ('Val/Mask/benign (24)_mask.png', 'mask')]),
    ('benign (241)', 'Val', [('Val/Image/benign (241).png', 'image'), ('Val/Mask/benign (241)_mask.png', 'mask')]),
    ('benign (242)', 'Val', [('Val/Image/benign (242).png', 'image'), ('Val/Mask/benign (242)_mask.png', 'mask')]),
    ('benign (243)', 'Val', [('Val/Image/benign (243).png', 'image'), ('Val/Mask/benign (243)_mask.png', 'mask')]),
    ('benign (246)', 'Val', [('Val/Image/benign (246).png', 'image'), ('Val/Mask/benign (246)_mask.png', 'mask')]),
    ('benign (247)', 'Val', [('Val/Image/benign (247).png', 'image'), ('Val/Mask/benign (247)_mask.png', 'mask')]),
    ('benign (251)', 'Val', [('Val/Image/benign (251).png', 'image'), ('Val/Mask/benign (251)_mask.png', 'mask')]),
    ('benign (252)', 'Val', [('Val/Image/benign (252).png', 'image'), ('Val/Mask/benign (252)_mask.png', 'mask')]),
    ('benign (257)', 'Val', [('Val/Image/benign (257).png', 'image'), ('Val/Mask/benign (257)_mask.png', 'mask')]),
    ('benign (259)', 'Val', [('Val/Image/benign (259).png', 'image'), ('Val/Mask/benign (259)_mask.png', 'mask')]),
    ('benign (26)', 'Val', [('Val/Image/benign (26).png', 'image'), ('Val/Mask/benign (26)_mask.png', 'mask')]),
    ('benign (260)', 'Val', [('Val/Image/benign (260).png', 'image'), ('Val/Mask/benign (260)_mask.png', 'mask')]),
    ('benign (265)', 'Val', [('Val/Image/benign (265).png', 'image'), ('Val/Mask/benign (265)_mask.png', 'mask')]),
    ('benign (269)', 'Val', [('Val/Image/benign (269).png', 'image'), ('Val/Mask/benign (269)_mask.png', 'mask')]),
    ('benign (278)', 'Val', [('Val/Image/benign (278).png', 'image'), ('Val/Mask/benign (278)_mask.png', 'mask')]),
    ('benign (280)', 'Val', [('Val/Image/benign (280).png', 'image'), ('Val/Mask/benign (280)_mask.png', 'mask')]),
    ('benign (282)', 'Val', [('Val/Image/benign (282).png', 'image'), ('Val/Mask/benign (282)_mask.png', 'mask')]),
    ('benign (285)', 'Val', [('Val/Image/benign (285).png', 'image'), ('Val/Mask/benign (285)_mask.png', 'mask')]),
    ('benign (287)', 'Val', [('Val/Image/benign (287).png', 'image'), ('Val/Mask/benign (287)_mask.png', 'mask')]),
    ('benign (288)', 'Val', [('Val/Image/benign (288).png', 'image'), ('Val/Mask/benign (288)_mask.png', 'mask')]),
    ('benign (29)', 'Val', [('Val/Image/benign (29).png', 'image'), ('Val/Mask/benign (29)_mask.png', 'mask')]),
    ('benign (290)', 'Val', [('Val/Image/benign (290).png', 'image'), ('Val/Mask/benign (290)_mask.png', 'mask')]),
    ('benign (291)', 'Val', [('Val/Image/benign (291).png', 'image'), ('Val/Mask/benign (291)_mask.png', 'mask')]),
    ('benign (293)', 'Val', [('Val/Image/benign (293).png', 'image'), ('Val/Mask/benign (293)_mask.png', 'mask')]),
    ('benign (295)', 'Val', [('Val/Image/benign (295).png', 'image'), ('Val/Mask/benign (295)_mask.png', 'mask')]),
    ('benign (298)', 'Val', [('Val/Image/benign (298).png', 'image'), ('Val/Mask/benign (298)_mask.png', 'mask')]),
    ('benign (300)', 'Val', [('Val/Image/benign (300).png', 'image'), ('Val/Mask/benign (300)_mask.png', 'mask')]),
    ('benign (301)', 'Val', [('Val/Image/benign (301).png', 'image'), ('Val/Mask/benign (301)_mask.png', 'mask')]),
    ('benign (302)', 'Val', [('Val/Image/benign (302).png', 'image'), ('Val/Mask/benign (302)_mask.png', 'mask')]),
    ('benign (306)', 'Val', [('Val/Image/benign (306).png', 'image'), ('Val/Mask/benign (306)_mask.png', 'mask')]),
    ('benign (307)', 'Val', [('Val/Image/benign (307).png', 'image'), ('Val/Mask/benign (307)_mask.png', 'mask')]),
    ('benign (315)', 'Val', [('Val/Image/benign (315).png', 'image'), ('Val/Mask/benign (315)_mask.png', 'mask')]),
    ('benign (316)', 'Val', [('Val/Image/benign (316).png', 'image'), ('Val/Mask/benign (316)_mask.png', 'mask')]),
    ('benign (320)', 'Val', [('Val/Image/benign (320).png', 'image'), ('Val/Mask/benign (320)_mask.png', 'mask')]),
    ('benign (323)', 'Val', [('Val/Image/benign (323).png', 'image'), ('Val/Mask/benign (323)_mask.png', 'mask')]),
    ('benign (327)', 'Val', [('Val/Image/benign (327).png', 'image'), ('Val/Mask/benign (327)_mask.png', 'mask')]),
    ('benign (330)', 'Val', [('Val/Image/benign (330).png', 'image'), ('Val/Mask/benign (330)_mask.png', 'mask')]),
    ('benign (334)', 'Val', [('Val/Image/benign (334).png', 'image'), ('Val/Mask/benign (334)_mask.png', 'mask')]),
    ('benign (335)', 'Val', [('Val/Image/benign (335).png', 'image'), ('Val/Mask/benign (335)_mask.png', 'mask')]),
    ('benign (338)', 'Val', [('Val/Image/benign (338).png', 'image'), ('Val/Mask/benign (338)_mask.png', 'mask')]),
    ('benign (341)', 'Val', [('Val/Image/benign (341).png', 'image'), ('Val/Mask/benign (341)_mask.png', 'mask')]),
    ('benign (343)', 'Val', [('Val/Image/benign (343).png', 'image'), ('Val/Mask/benign (343)_mask.png', 'mask')]),
    ('benign (344)', 'Val', [('Val/Image/benign (344).png', 'image'), ('Val/Mask/benign (344)_mask.png', 'mask')]),
    ('benign (349)', 'Val', [('Val/Image/benign (349).png', 'image'), ('Val/Mask/benign (349)_mask.png', 'mask')]),
    ('benign (352)', 'Val', [('Val/Image/benign (352).png', 'image'), ('Val/Mask/benign (352)_mask.png', 'mask')]),
    ('benign (357)', 'Val', [('Val/Image/benign (357).png', 'image'), ('Val/Mask/benign (357)_mask.png', 'mask')]),
    ('benign (359)', 'Val', [('Val/Image/benign (359).png', 'image'), ('Val/Mask/benign (359)_mask.png', 'mask')]),
    ('benign (361)', 'Val', [('Val/Image/benign (361).png', 'image'), ('Val/Mask/benign (361)_mask.png', 'mask')]),
    ('benign (362)', 'Val', [('Val/Image/benign (362).png', 'image'), ('Val/Mask/benign (362)_mask.png', 'mask')]),
    ('benign (363)', 'Val', [('Val/Image/benign (363).png', 'image'), ('Val/Mask/benign (363)_mask.png', 'mask')]),
    ('benign (373)', 'Val', [('Val/Image/benign (373).png', 'image'), ('Val/Mask/benign (373)_mask.png', 'mask')]),
    ('benign (374)', 'Val', [('Val/Image/benign (374).png', 'image'), ('Val/Mask/benign (374)_mask.png', 'mask')]),
    ('benign (375)', 'Val', [('Val/Image/benign (375).png', 'image'), ('Val/Mask/benign (375)_mask.png', 'mask')]),
    ('benign (380)', 'Val', [('Val/Image/benign (380).png', 'image'), ('Val/Mask/benign (380)_mask.png', 'mask')]),
    ('benign (396)', 'Val', [('Val/Image/benign (396).png', 'image'), ('Val/Mask/benign (396)_mask.png', 'mask')]),
    ('benign (4)', 'Val', [('Val/Image/benign (4).png', 'image'), ('Val/Mask/benign (4)_mask.png', 'mask')]),
    ('benign (406)', 'Val', [('Val/Image/benign (406).png', 'image'), ('Val/Mask/benign (406)_mask.png', 'mask')]),
    ('benign (407)', 'Val', [('Val/Image/benign (407).png', 'image'), ('Val/Mask/benign (407)_mask.png', 'mask')]),
    ('benign (409)', 'Val', [('Val/Image/benign (409).png', 'image'), ('Val/Mask/benign (409)_mask.png', 'mask')]),
    ('benign (411)', 'Val', [('Val/Image/benign (411).png', 'image'), ('Val/Mask/benign (411)_mask.png', 'mask')]),
    ('benign (415)', 'Val', [('Val/Image/benign (415).png', 'image'), ('Val/Mask/benign (415)_mask.png', 'mask')]),
    ('benign (417)', 'Val', [('Val/Image/benign (417).png', 'image'), ('Val/Mask/benign (417)_mask.png', 'mask')]),
    ('benign (421)', 'Val', [('Val/Image/benign (421).png', 'image'), ('Val/Mask/benign (421)_mask.png', 'mask')]),
    ('benign (431)', 'Val', [('Val/Image/benign (431).png', 'image'), ('Val/Mask/benign (431)_mask.png', 'mask')]),
    ('benign (434)', 'Val', [('Val/Image/benign (434).png', 'image'), ('Val/Mask/benign (434)_mask.png', 'mask')]),
    ('benign (437)', 'Val', [('Val/Image/benign (437).png', 'image'), ('Val/Mask/benign (437)_mask.png', 'mask')]),
    ('benign (49)', 'Val', [('Val/Image/benign (49).png', 'image'), ('Val/Mask/benign (49)_mask.png', 'mask')]),
    ('benign (5)', 'Val', [('Val/Image/benign (5).png', 'image'), ('Val/Mask/benign (5)_mask.png', 'mask')]),
    ('benign (51)', 'Val', [('Val/Image/benign (51).png', 'image'), ('Val/Mask/benign (51)_mask.png', 'mask')]),
    ('benign (56)', 'Val', [('Val/Image/benign (56).png', 'image'), ('Val/Mask/benign (56)_mask.png', 'mask')]),
    ('benign (59)', 'Val', [('Val/Image/benign (59).png', 'image'), ('Val/Mask/benign (59)_mask.png', 'mask')]),
    ('benign (72)', 'Val', [('Val/Image/benign (72).png', 'image'), ('Val/Mask/benign (72)_mask.png', 'mask')]),
    ('benign (74)', 'Val', [('Val/Image/benign (74).png', 'image'), ('Val/Mask/benign (74)_mask.png', 'mask')]),
    ('benign (8)', 'Val', [('Val/Image/benign (8).png', 'image'), ('Val/Mask/benign (8)_mask.png', 'mask')]),
    ('benign (81)', 'Val', [('Val/Image/benign (81).png', 'image'), ('Val/Mask/benign (81)_mask.png', 'mask')]),
    ('benign (87)', 'Val', [('Val/Image/benign (87).png', 'image'), ('Val/Mask/benign (87)_mask.png', 'mask')]),
    ('benign (9)', 'Val', [('Val/Image/benign (9).png', 'image'), ('Val/Mask/benign (9)_mask.png', 'mask')]),
    ('malignant (10)', 'Val', [('Val/Image/malignant (10).png', 'image'), ('Val/Mask/malignant (10)_mask.png', 'mask')]),
    ('malignant (100)', 'Val', [('Val/Image/malignant (100).png', 'image'), ('Val/Mask/malignant (100)_mask.png', 'mask')]),
    ('malignant (102)', 'Val', [('Val/Image/malignant (102).png', 'image'), ('Val/Mask/malignant (102)_mask.png', 'mask')]),
    ('malignant (106)', 'Val', [('Val/Image/malignant (106).png', 'image'), ('Val/Mask/malignant (106)_mask.png', 'mask')]),
    ('malignant (11)', 'Val', [('Val/Image/malignant (11).png', 'image'), ('Val/Mask/malignant (11)_mask.png', 'mask')]),
    ('malignant (110)', 'Val', [('Val/Image/malignant (110).png', 'image'), ('Val/Mask/malignant (110)_mask.png', 'mask')]),
    ('malignant (111)', 'Val', [('Val/Image/malignant (111).png', 'image'), ('Val/Mask/malignant (111)_mask.png', 'mask')]),
    ('malignant (112)', 'Val', [('Val/Image/malignant (112).png', 'image'), ('Val/Mask/malignant (112)_mask.png', 'mask')]),
    ('malignant (116)', 'Val', [('Val/Image/malignant (116).png', 'image'), ('Val/Mask/malignant (116)_mask.png', 'mask')]),
    ('malignant (117)', 'Val', [('Val/Image/malignant (117).png', 'image'), ('Val/Mask/malignant (117)_mask.png', 'mask')]),
    ('malignant (12)', 'Val', [('Val/Image/malignant (12).png', 'image'), ('Val/Mask/malignant (12)_mask.png', 'mask')]),
    ('malignant (128)', 'Val', [('Val/Image/malignant (128).png', 'image'), ('Val/Mask/malignant (128)_mask.png', 'mask')]),
    ('malignant (129)', 'Val', [('Val/Image/malignant (129).png', 'image'), ('Val/Mask/malignant (129)_mask.png', 'mask')]),
    ('malignant (13)', 'Val', [('Val/Image/malignant (13).png', 'image'), ('Val/Mask/malignant (13)_mask.png', 'mask')]),
    ('malignant (130)', 'Val', [('Val/Image/malignant (130).png', 'image'), ('Val/Mask/malignant (130)_mask.png', 'mask')]),
    ('malignant (138)', 'Val', [('Val/Image/malignant (138).png', 'image'), ('Val/Mask/malignant (138)_mask.png', 'mask')]),
    ('malignant (139)', 'Val', [('Val/Image/malignant (139).png', 'image'), ('Val/Mask/malignant (139)_mask.png', 'mask')]),
    ('malignant (140)', 'Val', [('Val/Image/malignant (140).png', 'image'), ('Val/Mask/malignant (140)_mask.png', 'mask')]),
    ('malignant (141)', 'Val', [('Val/Image/malignant (141).png', 'image'), ('Val/Mask/malignant (141)_mask.png', 'mask')]),
    ('malignant (148)', 'Val', [('Val/Image/malignant (148).png', 'image'), ('Val/Mask/malignant (148)_mask.png', 'mask')]),
    ('malignant (154)', 'Val', [('Val/Image/malignant (154).png', 'image'), ('Val/Mask/malignant (154)_mask.png', 'mask')]),
    ('malignant (155)', 'Val', [('Val/Image/malignant (155).png', 'image'), ('Val/Mask/malignant (155)_mask.png', 'mask')]),
    ('malignant (157)', 'Val', [('Val/Image/malignant (157).png', 'image'), ('Val/Mask/malignant (157)_mask.png', 'mask')]),
    ('malignant (161)', 'Val', [('Val/Image/malignant (161).png', 'image'), ('Val/Mask/malignant (161)_mask.png', 'mask')]),
    ('malignant (165)', 'Val', [('Val/Image/malignant (165).png', 'image'), ('Val/Mask/malignant (165)_mask.png', 'mask')]),
    ('malignant (167)', 'Val', [('Val/Image/malignant (167).png', 'image'), ('Val/Mask/malignant (167)_mask.png', 'mask')]),
    ('malignant (173)', 'Val', [('Val/Image/malignant (173).png', 'image'), ('Val/Mask/malignant (173)_mask.png', 'mask')]),
    ('malignant (178)', 'Val', [('Val/Image/malignant (178).png', 'image'), ('Val/Mask/malignant (178)_mask.png', 'mask')]),
    ('malignant (182)', 'Val', [('Val/Image/malignant (182).png', 'image'), ('Val/Mask/malignant (182)_mask.png', 'mask')]),
    ('malignant (186)', 'Val', [('Val/Image/malignant (186).png', 'image'), ('Val/Mask/malignant (186)_mask.png', 'mask')]),
    ('malignant (189)', 'Val', [('Val/Image/malignant (189).png', 'image'), ('Val/Mask/malignant (189)_mask.png', 'mask')]),
    ('malignant (190)', 'Val', [('Val/Image/malignant (190).png', 'image'), ('Val/Mask/malignant (190)_mask.png', 'mask')]),
    ('malignant (196)', 'Val', [('Val/Image/malignant (196).png', 'image'), ('Val/Mask/malignant (196)_mask.png', 'mask')]),
    ('malignant (20)', 'Val', [('Val/Image/malignant (20).png', 'image'), ('Val/Mask/malignant (20)_mask.png', 'mask')]),
    ('malignant (200)', 'Val', [('Val/Image/malignant (200).png', 'image'), ('Val/Mask/malignant (200)_mask.png', 'mask')]),
    ('malignant (202)', 'Val', [('Val/Image/malignant (202).png', 'image'), ('Val/Mask/malignant (202)_mask.png', 'mask')]),
    ('malignant (203)', 'Val', [('Val/Image/malignant (203).png', 'image'), ('Val/Mask/malignant (203)_mask.png', 'mask')]),
    ('malignant (206)', 'Val', [('Val/Image/malignant (206).png', 'image'), ('Val/Mask/malignant (206)_mask.png', 'mask')]),
    ('malignant (208)', 'Val', [('Val/Image/malignant (208).png', 'image'), ('Val/Mask/malignant (208)_mask.png', 'mask')]),
    ('malignant (22)', 'Val', [('Val/Image/malignant (22).png', 'image'), ('Val/Mask/malignant (22)_mask.png', 'mask')]),
    ('malignant (25)', 'Val', [('Val/Image/malignant (25).png', 'image'), ('Val/Mask/malignant (25)_mask.png', 'mask')]),
    ('malignant (29)', 'Val', [('Val/Image/malignant (29).png', 'image'), ('Val/Mask/malignant (29)_mask.png', 'mask')]),
    ('malignant (30)', 'Val', [('Val/Image/malignant (30).png', 'image'), ('Val/Mask/malignant (30)_mask.png', 'mask')]),
    ('malignant (31)', 'Val', [('Val/Image/malignant (31).png', 'image'), ('Val/Mask/malignant (31)_mask.png', 'mask')]),
    ('malignant (34)', 'Val', [('Val/Image/malignant (34).png', 'image'), ('Val/Mask/malignant (34)_mask.png', 'mask')]),
    ('malignant (38)', 'Val', [('Val/Image/malignant (38).png', 'image'), ('Val/Mask/malignant (38)_mask.png', 'mask')]),
    ('malignant (4)', 'Val', [('Val/Image/malignant (4).png', 'image'), ('Val/Mask/malignant (4)_mask.png', 'mask')]),
    ('malignant (42)', 'Val', [('Val/Image/malignant (42).png', 'image'), ('Val/Mask/malignant (42)_mask.png', 'mask')]),
    ('malignant (46)', 'Val', [('Val/Image/malignant (46).png', 'image'), ('Val/Mask/malignant (46)_mask.png', 'mask')]),
    ('malignant (48)', 'Val', [('Val/Image/malignant (48).png', 'image'), ('Val/Mask/malignant (48)_mask.png', 'mask')]),
    ('malignant (49)', 'Val', [('Val/Image/malignant (49).png', 'image'), ('Val/Mask/malignant (49)_mask.png', 'mask')]),
    ('malignant (50)', 'Val', [('Val/Image/malignant (50).png', 'image'), ('Val/Mask/malignant (50)_mask.png', 'mask')]),
    ('malignant (53)', 'Val', [('Val/Image/malignant (53).png', 'image'), ('Val/Mask/malignant (53)_mask.png', 'mask')]),
    ('malignant (56)', 'Val', [('Val/Image/malignant (56).png', 'image'), ('Val/Mask/malignant (56)_mask.png', 'mask')]),
    ('malignant (62)', 'Val', [('Val/Image/malignant (62).png', 'image'), ('Val/Mask/malignant (62)_mask.png', 'mask')]),
    ('malignant (73)', 'Val', [('Val/Image/malignant (73).png', 'image'), ('Val/Mask/malignant (73)_mask.png', 'mask')]),
    ('malignant (74)', 'Val', [('Val/Image/malignant (74).png', 'image'), ('Val/Mask/malignant (74)_mask.png', 'mask')]),
    ('malignant (75)', 'Val', [('Val/Image/malignant (75).png', 'image'), ('Val/Mask/malignant (75)_mask.png', 'mask')]),
    ('malignant (78)', 'Val', [('Val/Image/malignant (78).png', 'image'), ('Val/Mask/malignant (78)_mask.png', 'mask')]),
    ('malignant (88)', 'Val', [('Val/Image/malignant (88).png', 'image'), ('Val/Mask/malignant (88)_mask.png', 'mask')]),
    ('malignant (89)', 'Val', [('Val/Image/malignant (89).png', 'image'), ('Val/Mask/malignant (89)_mask.png', 'mask')]),
    ('malignant (91)', 'Val', [('Val/Image/malignant (91).png', 'image'), ('Val/Mask/malignant (91)_mask.png', 'mask')]),
    ('malignant (95)', 'Val', [('Val/Image/malignant (95).png', 'image'), ('Val/Mask/malignant (95)_mask.png', 'mask')])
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
assert digest.hexdigest() == '897c39c7b521399a8156236b06ab12b6ff3c5b8aea1cc275860f1161b7e5cac9', '数据文件与项目评测集不一致'
sample_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
counts = {split: sum(row['split'] == split for row in rows) for split in sorted({row['split'] for row in rows})}
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'BUSI', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': count} for split, count in counts.items()],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('BUSI', len(rows), 'samples verified')
PYINDEX
```

已有数据时运行以下检查，检查通过后可跳过重复准备。

```bash
DATASET_DIR="$SEG_DATA_ROOT/BUSI" python3 - <<'PYDATA'
import json, os
from pathlib import Path
root = Path(os.environ['DATASET_DIR'])
manifest = json.loads((root / 'dataset_manifest.json').read_text())
rows = [json.loads(line) for line in (root / 'evaluation_samples.jsonl').read_text().splitlines() if line.strip()]
assert len(rows) == manifest['sample_count']
missing = [asset['path'] for row in rows for asset in row['assets'] if not (root / asset['path']).is_file()]
assert not missing, missing[:10]
print(root, len(rows), 'samples, referenced files present')
PYDATA
```

### 2. 创建或激活共享环境

本模型使用 `seg-pytorch-npu`，环境路径为 `$ENV_DIR`，该环境由 53 个模型共享，见 [环境映射](../../environment/model_environment.csv)。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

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
for line in (Path(os.environ['MODEL_DIR']) / 'requirements-npu.txt').read_text().splitlines():
    line = line.strip()
    if line and not line.startswith('#') and '==' in line:
        name, expected = line.split('==', 1)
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
  -r "$PWD/segmentation/qiuchuangxin/Model/CIDAS__clipseg-rd64-refined/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/ChongCong__Medical-SAM3/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/bwittmann__vesselFM/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/PramaLLC__BEN2/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/shi-labs__oneformer_ade20k_swin_tiny/requirements-npu.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

模型文件来自 [ayoubkirouane/Breast-Cancer_SAM_v1](https://huggingface.co/ayoubkirouane/Breast-Cancer_SAM_v1)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/pytorch_model.bin`

```bash
WEIGHT="$MODEL_DIR/weights/weights/pytorch_model.bin"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.pytorch_model.bin.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/ayoubkirouane/Breast-Cancer_SAM_v1/resolve/main/pytorch_model.bin' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

```text
weights/
├── model.json
├── runtime_dependencies.json
├── processor/preprocessor_config.json
└── weights/
    ├── config.json
    └── pytorch_model.bin
```

### 4. 运行推理和评分

单样本检查处理 BUSI `Val` 的 1 张图像，使用 NPU 逻辑卡 0、FP32、种子 42、4 个线程和零次预热。`full` 会执行推理、导出及评分。成功后可用 `evaluate.py` 独立重算评测包。

```bash
mkdir -p "$MODEL_DIR/result"
RUN_DIR="$(mktemp -d "$MODEL_DIR/result/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset BUSI --split Val \
  --limit 1 --warmup 0 --threads 4 --seed 42 --result-dir "$RUN_DIR" && \
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

全量运行将创建新的目录，并处理所选划分全部样本。每次复跑重新执行以下命令，以创建新的目录。

```bash
RUN_DIR="$(mktemp -d "$MODEL_DIR/result/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset BUSI --split Val \
  --warmup 0 --threads 4 --seed 42 --result-dir "$RUN_DIR" && \
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

结果位于 `$RUN_DIR/results.json`，运行设备位于 `$RUN_DIR/environment.json`，计时位于 `$RUN_DIR/timing.json`，评测包位于 `$RUN_DIR/coco_bundle/`，独立评分结果位于 `$RUN_DIR/evaluated_results.json`。指标及验收字段见上文，模型适配见 [npu_fit.md](npu_fit.md)。
