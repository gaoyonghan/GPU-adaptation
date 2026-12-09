# Xenova__modnet

## 模型与评测方案

输入人像图像，预测前景透明度。本项目对 alpha 输出阈值化后评估前景区域。 本项目验证的任务为 **人像alpha抠图**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| PPM-100 | `public_eval_100` | 100 图像 |

使用已封装的全部 100 张公开图像及 JPEG alpha 标注，保持原长宽比预处理。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/Xenova__modnet
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="Xenova__modnet"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/Xenova__modnet"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-keras-cpu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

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

### 3. 单样本推理与评分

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

### 4. 全量推理与评分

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

### 5. 验收结果

| 文件 | 核对内容 |
| --- | --- |
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.IoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。 IoU 和区域 AP 衡量阈值化掩码，连续 alpha 的误差指标需按其对应协议另行计算。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/Xenova__modnet"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-keras-cpu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `PPM-100` 的 `public_eval_100`，清单中共 100 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`PPM-100/`

```text
PPM-100/
  dataset_manifest.json
  evaluation_samples.jsonl
  train/alpha/
  train/fg/
  val/alpha/
  val/fg/
```

PPM-100 评测包含 100 张图像及 alpha 标注。请从 [作者提供的下载页](https://github.com/ZHKKKe/PPM#download) 手动下载数据，将图像和 alpha 标注整理到 `910b/dataset/segmentation/PPM-100/` 下的 `train/fg/`、`train/alpha/`、`val/fg/` 和 `val/alpha/`，并保留原文件名。作者说明公开版替换了论文中的少量图像，下面的校验会检查是否与本项目评测文件一致。


将上述目录中的文件准备完成后，执行以下命令核对原始文件并生成该评测划分的索引。已有清单时可跳至后面的检查。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYINDEX'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'PPM-100'
entries = [
    ('14299313536_ea3e61076c_o', 'public_eval_100', [('train/fg/14299313536_ea3e61076c_o.jpg', 'image'), ('train/alpha/14299313536_ea3e61076c_o.jpg', 'ground_truth')]),
    ('14429083354_23c8fddff5_o', 'public_eval_100', [('train/fg/14429083354_23c8fddff5_o.jpg', 'image'), ('train/alpha/14429083354_23c8fddff5_o.jpg', 'ground_truth')]),
    ('14559969490_d33552a324_o', 'public_eval_100', [('train/fg/14559969490_d33552a324_o.jpg', 'image'), ('train/alpha/14559969490_d33552a324_o.jpg', 'ground_truth')]),
    ('14561870264_b21b665f1f_o', 'public_eval_100', [('train/fg/14561870264_b21b665f1f_o.jpg', 'image'), ('train/alpha/14561870264_b21b665f1f_o.jpg', 'ground_truth')]),
    ('14996438642_58c976f957_o', 'public_eval_100', [('train/fg/14996438642_58c976f957_o.jpg', 'image'), ('train/alpha/14996438642_58c976f957_o.jpg', 'ground_truth')]),
    ('15484589590_aa8c549b09_o', 'public_eval_100', [('train/fg/15484589590_aa8c549b09_o.jpg', 'image'), ('train/alpha/15484589590_aa8c549b09_o.jpg', 'ground_truth')]),
    ('16033420983_bf2714ea70_o', 'public_eval_100', [('train/fg/16033420983_bf2714ea70_o.jpg', 'image'), ('train/alpha/16033420983_bf2714ea70_o.jpg', 'ground_truth')]),
    ('16617208122_d49f100f58_o', 'public_eval_100', [('train/fg/16617208122_d49f100f58_o.jpg', 'image'), ('train/alpha/16617208122_d49f100f58_o.jpg', 'ground_truth')]),
    ('16756405415_234c47784a_o', 'public_eval_100', [('train/fg/16756405415_234c47784a_o.jpg', 'image'), ('train/alpha/16756405415_234c47784a_o.jpg', 'ground_truth')]),
    ('17012922300_f46d4cace9_o', 'public_eval_100', [('train/fg/17012922300_f46d4cace9_o.jpg', 'image'), ('train/alpha/17012922300_f46d4cace9_o.jpg', 'ground_truth')]),
    ('17692337940_44dfe102df_o', 'public_eval_100', [('train/fg/17692337940_44dfe102df_o.jpg', 'image'), ('train/alpha/17692337940_44dfe102df_o.jpg', 'ground_truth')]),
    ('17876927642_a73799528c_o', 'public_eval_100', [('train/fg/17876927642_a73799528c_o.jpg', 'image'), ('train/alpha/17876927642_a73799528c_o.jpg', 'ground_truth')]),
    ('18426592324_902aace2eb_o', 'public_eval_100', [('train/fg/18426592324_902aace2eb_o.jpg', 'image'), ('train/alpha/18426592324_902aace2eb_o.jpg', 'ground_truth')]),
    ('19045402063_8d68cda3e2_o', 'public_eval_100', [('train/fg/19045402063_8d68cda3e2_o.jpg', 'image'), ('train/alpha/19045402063_8d68cda3e2_o.jpg', 'ground_truth')]),
    ('19551619800_2c7ac67584_o', 'public_eval_100', [('train/fg/19551619800_2c7ac67584_o.jpg', 'image'), ('train/alpha/19551619800_2c7ac67584_o.jpg', 'ground_truth')]),
    ('1991971655_d7182c30e6_o', 'public_eval_100', [('train/fg/1991971655_d7182c30e6_o.jpg', 'image'), ('train/alpha/1991971655_d7182c30e6_o.jpg', 'ground_truth')]),
    ('2133184216_18d38525a2_o', 'public_eval_100', [('train/fg/2133184216_18d38525a2_o.jpg', 'image'), ('train/alpha/2133184216_18d38525a2_o.jpg', 'ground_truth')]),
    ('21440655004_9042e41252_o', 'public_eval_100', [('train/fg/21440655004_9042e41252_o.jpg', 'image'), ('train/alpha/21440655004_9042e41252_o.jpg', 'ground_truth')]),
    ('22037305096_d4f7a80070_o', 'public_eval_100', [('train/fg/22037305096_d4f7a80070_o.jpg', 'image'), ('train/alpha/22037305096_d4f7a80070_o.jpg', 'ground_truth')]),
    ('2251211039_514e0d6381_o', 'public_eval_100', [('train/fg/2251211039_514e0d6381_o.jpg', 'image'), ('train/alpha/2251211039_514e0d6381_o.jpg', 'ground_truth')]),
    ('2286375093_90e0f3bd5c_o', 'public_eval_100', [('train/fg/2286375093_90e0f3bd5c_o.jpg', 'image'), ('train/alpha/2286375093_90e0f3bd5c_o.jpg', 'ground_truth')]),
    ('23182124263_f73a7659f1_o', 'public_eval_100', [('train/fg/23182124263_f73a7659f1_o.jpg', 'image'), ('train/alpha/23182124263_f73a7659f1_o.jpg', 'ground_truth')]),
    ('2399432208_47d240db23_o', 'public_eval_100', [('train/fg/2399432208_47d240db23_o.jpg', 'image'), ('train/alpha/2399432208_47d240db23_o.jpg', 'ground_truth')]),
    ('2597446670_7603493d92_o', 'public_eval_100', [('train/fg/2597446670_7603493d92_o.jpg', 'image'), ('train/alpha/2597446670_7603493d92_o.jpg', 'ground_truth')]),
    ('2712595293_2a811baf51_o', 'public_eval_100', [('train/fg/2712595293_2a811baf51_o.jpg', 'image'), ('train/alpha/2712595293_2a811baf51_o.jpg', 'ground_truth')]),
    ('27128793201_8b80f08b59_o', 'public_eval_100', [('train/fg/27128793201_8b80f08b59_o.jpg', 'image'), ('train/alpha/27128793201_8b80f08b59_o.jpg', 'ground_truth')]),
    ('27378578609_9fb95e6d18_o', 'public_eval_100', [('train/fg/27378578609_9fb95e6d18_o.jpg', 'image'), ('train/alpha/27378578609_9fb95e6d18_o.jpg', 'ground_truth')]),
    ('27438080369_61ae60ab4a_o', 'public_eval_100', [('train/fg/27438080369_61ae60ab4a_o.jpg', 'image'), ('train/alpha/27438080369_61ae60ab4a_o.jpg', 'ground_truth')]),
    ('27755397158_5f9af325ab_5k', 'public_eval_100', [('train/fg/27755397158_5f9af325ab_5k.jpg', 'image'), ('train/alpha/27755397158_5f9af325ab_5k.jpg', 'ground_truth')]),
    ('28068209155_efecedf6ee_o', 'public_eval_100', [('train/fg/28068209155_efecedf6ee_o.jpg', 'image'), ('train/alpha/28068209155_efecedf6ee_o.jpg', 'ground_truth')]),
    ('29556012541_3942bae649_o', 'public_eval_100', [('train/fg/29556012541_3942bae649_o.jpg', 'image'), ('train/alpha/29556012541_3942bae649_o.jpg', 'ground_truth')]),
    ('3104502752_cb935c1f0b_o', 'public_eval_100', [('train/fg/3104502752_cb935c1f0b_o.jpg', 'image'), ('train/alpha/3104502752_cb935c1f0b_o.jpg', 'ground_truth')]),
    ('31137397232_5fbec8697b_o', 'public_eval_100', [('train/fg/31137397232_5fbec8697b_o.jpg', 'image'), ('train/alpha/31137397232_5fbec8697b_o.jpg', 'ground_truth')]),
    ('31727147035_ef01d2496d_o', 'public_eval_100', [('train/fg/31727147035_ef01d2496d_o.jpg', 'image'), ('train/alpha/31727147035_ef01d2496d_o.jpg', 'ground_truth')]),
    ('32552705987_fbc78cd29e_o', 'public_eval_100', [('train/fg/32552705987_fbc78cd29e_o.jpg', 'image'), ('train/alpha/32552705987_fbc78cd29e_o.jpg', 'ground_truth')]),
    ('32602381061_7fe6c8e201_o', 'public_eval_100', [('train/fg/32602381061_7fe6c8e201_o.jpg', 'image'), ('train/alpha/32602381061_7fe6c8e201_o.jpg', 'ground_truth')]),
    ('32680360593_196431a953_o', 'public_eval_100', [('train/fg/32680360593_196431a953_o.jpg', 'image'), ('train/alpha/32680360593_196431a953_o.jpg', 'ground_truth')]),
    ('3284532104_aaf266bfb3_o', 'public_eval_100', [('train/fg/3284532104_aaf266bfb3_o.jpg', 'image'), ('train/alpha/3284532104_aaf266bfb3_o.jpg', 'ground_truth')]),
    ('33417724542_f25ee4ced7_o', 'public_eval_100', [('train/fg/33417724542_f25ee4ced7_o.jpg', 'image'), ('train/alpha/33417724542_f25ee4ced7_o.jpg', 'ground_truth')]),
    ('34504878700_d626a8a3c6_o', 'public_eval_100', [('train/fg/34504878700_d626a8a3c6_o.jpg', 'image'), ('train/alpha/34504878700_d626a8a3c6_o.jpg', 'ground_truth')]),
    ('34763377415_22eae5b6bc_o', 'public_eval_100', [('train/fg/34763377415_22eae5b6bc_o.jpg', 'image'), ('train/alpha/34763377415_22eae5b6bc_o.jpg', 'ground_truth')]),
    ('35290106894_9725c465a6_o', 'public_eval_100', [('train/fg/35290106894_9725c465a6_o.jpg', 'image'), ('train/alpha/35290106894_9725c465a6_o.jpg', 'ground_truth')]),
    ('35463429630_eed47d744a_o', 'public_eval_100', [('train/fg/35463429630_eed47d744a_o.jpg', 'image'), ('train/alpha/35463429630_eed47d744a_o.jpg', 'ground_truth')]),
    ('35998070871_36c398b9c6_o', 'public_eval_100', [('train/fg/35998070871_36c398b9c6_o.jpg', 'image'), ('train/alpha/35998070871_36c398b9c6_o.jpg', 'ground_truth')]),
    ('36959512493_b6c1cc8e4e_o', 'public_eval_100', [('train/fg/36959512493_b6c1cc8e4e_o.jpg', 'image'), ('train/alpha/36959512493_b6c1cc8e4e_o.jpg', 'ground_truth')]),
    ('40582488762_3ff469cfd2_o', 'public_eval_100', [('train/fg/40582488762_3ff469cfd2_o.jpg', 'image'), ('train/alpha/40582488762_3ff469cfd2_o.jpg', 'ground_truth')]),
    ('4065842143_71bd1d0b2f_o', 'public_eval_100', [('train/fg/4065842143_71bd1d0b2f_o.jpg', 'image'), ('train/alpha/4065842143_71bd1d0b2f_o.jpg', 'ground_truth')]),
    ('4082044950_d82c95164b_o', 'public_eval_100', [('train/fg/4082044950_d82c95164b_o.jpg', 'image'), ('train/alpha/4082044950_d82c95164b_o.jpg', 'ground_truth')]),
    ('41151764511_4c31d91009_o', 'public_eval_100', [('train/fg/41151764511_4c31d91009_o.jpg', 'image'), ('train/alpha/41151764511_4c31d91009_o.jpg', 'ground_truth')]),
    ('4262720719_98b283b577_o', 'public_eval_100', [('train/fg/4262720719_98b283b577_o.jpg', 'image'), ('train/alpha/4262720719_98b283b577_o.jpg', 'ground_truth')]),
    ('4519591952_a28ec51c93_o', 'public_eval_100', [('train/fg/4519591952_a28ec51c93_o.jpg', 'image'), ('train/alpha/4519591952_a28ec51c93_o.jpg', 'ground_truth')]),
    ('45694792702_d9488ff191_o', 'public_eval_100', [('train/fg/45694792702_d9488ff191_o.jpg', 'image'), ('train/alpha/45694792702_d9488ff191_o.jpg', 'ground_truth')]),
    ('4695247296_a73cc1feef_o', 'public_eval_100', [('train/fg/4695247296_a73cc1feef_o.jpg', 'image'), ('train/alpha/4695247296_a73cc1feef_o.jpg', 'ground_truth')]),
    ('48020524488_499f7403f3_o', 'public_eval_100', [('train/fg/48020524488_499f7403f3_o.jpg', 'image'), ('train/alpha/48020524488_499f7403f3_o.jpg', 'ground_truth')]),
    ('48035016352_7cda75fccd_o', 'public_eval_100', [('train/fg/48035016352_7cda75fccd_o.jpg', 'image'), ('train/alpha/48035016352_7cda75fccd_o.jpg', 'ground_truth')]),
    ('4814717217_51bd4859dc_o', 'public_eval_100', [('train/fg/4814717217_51bd4859dc_o.jpg', 'image'), ('train/alpha/4814717217_51bd4859dc_o.jpg', 'ground_truth')]),
    ('48624730818_67ff3c2811_o', 'public_eval_100', [('train/fg/48624730818_67ff3c2811_o.jpg', 'image'), ('train/alpha/48624730818_67ff3c2811_o.jpg', 'ground_truth')]),
    ('49020513826_d8fffe604d_o', 'public_eval_100', [('train/fg/49020513826_d8fffe604d_o.jpg', 'image'), ('train/alpha/49020513826_d8fffe604d_o.jpg', 'ground_truth')]),
    ('49570726843_7e8c5d61e7_o', 'public_eval_100', [('train/fg/49570726843_7e8c5d61e7_o.jpg', 'image'), ('train/alpha/49570726843_7e8c5d61e7_o.jpg', 'ground_truth')]),
    ('49740440761_f9ffe43f60_o', 'public_eval_100', [('train/fg/49740440761_f9ffe43f60_o.jpg', 'image'), ('train/alpha/49740440761_f9ffe43f60_o.jpg', 'ground_truth')]),
    ('50048955706_7d520d5a19_o', 'public_eval_100', [('train/fg/50048955706_7d520d5a19_o.jpg', 'image'), ('train/alpha/50048955706_7d520d5a19_o.jpg', 'ground_truth')]),
    ('50131649212_e89fcd353b_o', 'public_eval_100', [('train/fg/50131649212_e89fcd353b_o.jpg', 'image'), ('train/alpha/50131649212_e89fcd353b_o.jpg', 'ground_truth')]),
    ('50238484256_6c8d245d7a_o', 'public_eval_100', [('train/fg/50238484256_6c8d245d7a_o.jpg', 'image'), ('train/alpha/50238484256_6c8d245d7a_o.jpg', 'ground_truth')]),
    ('50412671508_364056eabb_o', 'public_eval_100', [('train/fg/50412671508_364056eabb_o.jpg', 'image'), ('train/alpha/50412671508_364056eabb_o.jpg', 'ground_truth')]),
    ('506937171_b73ff1c24b_o', 'public_eval_100', [('train/fg/506937171_b73ff1c24b_o.jpg', 'image'), ('train/alpha/506937171_b73ff1c24b_o.jpg', 'ground_truth')]),
    ('5475151559_0245f5ca69_o', 'public_eval_100', [('train/fg/5475151559_0245f5ca69_o.jpg', 'image'), ('train/alpha/5475151559_0245f5ca69_o.jpg', 'ground_truth')]),
    ('5568806374_e947232b97_o', 'public_eval_100', [('train/fg/5568806374_e947232b97_o.jpg', 'image'), ('train/alpha/5568806374_e947232b97_o.jpg', 'ground_truth')]),
    ('5588687863_a7160d7922_o', 'public_eval_100', [('train/fg/5588687863_a7160d7922_o.jpg', 'image'), ('train/alpha/5588687863_a7160d7922_o.jpg', 'ground_truth')]),
    ('5605413616_a369eeb580_o', 'public_eval_100', [('train/fg/5605413616_a369eeb580_o.jpg', 'image'), ('train/alpha/5605413616_a369eeb580_o.jpg', 'ground_truth')]),
    ('5606410404_3ebf4b1d58_o', 'public_eval_100', [('train/fg/5606410404_3ebf4b1d58_o.jpg', 'image'), ('train/alpha/5606410404_3ebf4b1d58_o.jpg', 'ground_truth')]),
    ('562923769_48519f411e_o', 'public_eval_100', [('train/fg/562923769_48519f411e_o.jpg', 'image'), ('train/alpha/562923769_48519f411e_o.jpg', 'ground_truth')]),
    ('5856163574_fd870a0e1d_o', 'public_eval_100', [('train/fg/5856163574_fd870a0e1d_o.jpg', 'image'), ('train/alpha/5856163574_fd870a0e1d_o.jpg', 'ground_truth')]),
    ('5972392747_8c19036ff0_o', 'public_eval_100', [('train/fg/5972392747_8c19036ff0_o.jpg', 'image'), ('train/alpha/5972392747_8c19036ff0_o.jpg', 'ground_truth')]),
    ('6146816_556eaff97f_o', 'public_eval_100', [('train/fg/6146816_556eaff97f_o.jpg', 'image'), ('train/alpha/6146816_556eaff97f_o.jpg', 'ground_truth')]),
    ('6542415853_7f81703517_o', 'public_eval_100', [('train/fg/6542415853_7f81703517_o.jpg', 'image'), ('train/alpha/6542415853_7f81703517_o.jpg', 'ground_truth')]),
    ('7014439975_7ba69c1abe_o', 'public_eval_100', [('train/fg/7014439975_7ba69c1abe_o.jpg', 'image'), ('train/alpha/7014439975_7ba69c1abe_o.jpg', 'ground_truth')]),
    ('7050227021_4898a00341_o', 'public_eval_100', [('train/fg/7050227021_4898a00341_o.jpg', 'image'), ('train/alpha/7050227021_4898a00341_o.jpg', 'ground_truth')]),
    ('7085121445_1165c4a561_o', 'public_eval_100', [('train/fg/7085121445_1165c4a561_o.jpg', 'image'), ('train/alpha/7085121445_1165c4a561_o.jpg', 'ground_truth')]),
    ('7199196364_b799dd85a7_o', 'public_eval_100', [('train/fg/7199196364_b799dd85a7_o.jpg', 'image'), ('train/alpha/7199196364_b799dd85a7_o.jpg', 'ground_truth')]),
    ('7563506064_09918edbde_o', 'public_eval_100', [('train/fg/7563506064_09918edbde_o.jpg', 'image'), ('train/alpha/7563506064_09918edbde_o.jpg', 'ground_truth')]),
    ('7672088804_38b388f59e_o', 'public_eval_100', [('train/fg/7672088804_38b388f59e_o.jpg', 'image'), ('train/alpha/7672088804_38b388f59e_o.jpg', 'ground_truth')]),
    ('7933140068_61793b7f1e_o', 'public_eval_100', [('train/fg/7933140068_61793b7f1e_o.jpg', 'image'), ('train/alpha/7933140068_61793b7f1e_o.jpg', 'ground_truth')]),
    ('8038262829_c8e4aef99c_o', 'public_eval_100', [('train/fg/8038262829_c8e4aef99c_o.jpg', 'image'), ('train/alpha/8038262829_c8e4aef99c_o.jpg', 'ground_truth')]),
    ('8079007331_4f6a2caaea_o', 'public_eval_100', [('train/fg/8079007331_4f6a2caaea_o.jpg', 'image'), ('train/alpha/8079007331_4f6a2caaea_o.jpg', 'ground_truth')]),
    ('8196666445_52d7c14300_o', 'public_eval_100', [('train/fg/8196666445_52d7c14300_o.jpg', 'image'), ('train/alpha/8196666445_52d7c14300_o.jpg', 'ground_truth')]),
    ('8505149244_f85e4aa75d_o', 'public_eval_100', [('train/fg/8505149244_f85e4aa75d_o.jpg', 'image'), ('train/alpha/8505149244_f85e4aa75d_o.jpg', 'ground_truth')]),
    ('8646915801_429929b96a_o', 'public_eval_100', [('train/fg/8646915801_429929b96a_o.jpg', 'image'), ('train/alpha/8646915801_429929b96a_o.jpg', 'ground_truth')]),
    ('8881079923_af57ddb8df_o', 'public_eval_100', [('train/fg/8881079923_af57ddb8df_o.jpg', 'image'), ('train/alpha/8881079923_af57ddb8df_o.jpg', 'ground_truth')]),
    ('9588042894_3311442be9_o', 'public_eval_100', [('train/fg/9588042894_3311442be9_o.jpg', 'image'), ('train/alpha/9588042894_3311442be9_o.jpg', 'ground_truth')]),
    ('9646653607_63bcb2f669_o', 'public_eval_100', [('train/fg/9646653607_63bcb2f669_o.jpg', 'image'), ('train/alpha/9646653607_63bcb2f669_o.jpg', 'ground_truth')]),
    ('13179159164_1a4ae8d085_o', 'public_eval_100', [('val/fg/13179159164_1a4ae8d085_o.jpg', 'image'), ('val/alpha/13179159164_1a4ae8d085_o.jpg', 'ground_truth')]),
    ('15372445161_8f9a002163_o', 'public_eval_100', [('val/fg/15372445161_8f9a002163_o.jpg', 'image'), ('val/alpha/15372445161_8f9a002163_o.jpg', 'ground_truth')]),
    ('16731963546_3148ea2b33_o', 'public_eval_100', [('val/fg/16731963546_3148ea2b33_o.jpg', 'image'), ('val/alpha/16731963546_3148ea2b33_o.jpg', 'ground_truth')]),
    ('17464489461_0e158881db_o', 'public_eval_100', [('val/fg/17464489461_0e158881db_o.jpg', 'image'), ('val/alpha/17464489461_0e158881db_o.jpg', 'ground_truth')]),
    ('24179781765_21532649fd_o', 'public_eval_100', [('val/fg/24179781765_21532649fd_o.jpg', 'image'), ('val/alpha/24179781765_21532649fd_o.jpg', 'ground_truth')]),
    ('26843142809_f237ef41de_o', 'public_eval_100', [('val/fg/26843142809_f237ef41de_o.jpg', 'image'), ('val/alpha/26843142809_f237ef41de_o.jpg', 'ground_truth')]),
    ('48625101712_675622d1f4_o', 'public_eval_100', [('val/fg/48625101712_675622d1f4_o.jpg', 'image'), ('val/alpha/48625101712_675622d1f4_o.jpg', 'ground_truth')]),
    ('49158639747_c516378273_o', 'public_eval_100', [('val/fg/49158639747_c516378273_o.jpg', 'image'), ('val/alpha/49158639747_c516378273_o.jpg', 'ground_truth')]),
    ('5588688353_3426d4b5d9_o', 'public_eval_100', [('val/fg/5588688353_3426d4b5d9_o.jpg', 'image'), ('val/alpha/5588688353_3426d4b5d9_o.jpg', 'ground_truth')]),
    ('8611028976_bd1f1bd214_o', 'public_eval_100', [('val/fg/8611028976_bd1f1bd214_o.jpg', 'image'), ('val/alpha/8611028976_bd1f1bd214_o.jpg', 'ground_truth')])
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
assert digest.hexdigest() == 'f2f20f038adbd95d494360cde893cced9e96afddca033c63e7502fc8a1d404f3', '数据文件与项目评测集不一致'
sample_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
counts = {split: sum(row['split'] == split for row in rows) for split in sorted({row['split'] for row in rows})}
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'PPM-100', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': count} for split, count in counts.items()],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('PPM-100', len(rows), 'samples verified')
PYINDEX
```

已有数据运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['PPM-100']:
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

本模型使用 `seg-keras-cpu`，环境路径为 `$ENV_DIR`，共享范围为 共 7 个模型，见 [环境映射](../../environment/model_environment.csv)。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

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
python -c 'import acl, numpy, PIL, onnx; print(numpy.__version__, PIL.__version__, onnx.__version__, "ACL import OK")'
```

首次创建时从 `910b/` 根目录执行以下命令，安装完成后执行上面的版本与设备检查。现有环境检查失败时，在移走旧环境后重建。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
python3.11 -m venv --copies "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --index-url https://pypi.org/simple \
  -r "$PWD/segmentation/qiuchuangxin/Model/Narsil__pet-segmentation/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/onnx-community__BEN2-ONNX/requirements-npu.txt"
python -m pip install --index-url https://pypi.org/simple tensorflow==2.21.0 tf-keras==2.21.0
python -m pip check
python -c 'import acl, numpy, PIL, onnx; print(numpy.__version__, PIL.__version__, onnx.__version__, "ACL import OK")'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

模型文件来自 [Xenova/modnet](https://huggingface.co/Xenova/modnet)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/onnx/model.onnx`

```bash
WEIGHT="$MODEL_DIR/weights/weights/onnx/model.onnx"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights/onnx"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/onnx/.model.onnx.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

Ascend 运行需要与图像预处理尺寸相匹配的 OM。下列命令编译本评测集所需尺寸，已存在的文件直接复用。ATC 需要可用的 CANN 编译环境。

```bash
for SIZE in 512x512 512x544 512x576 512x608 512x640 512x672 512x704 512x736 512x768 512x800 672x512 736x512 768x512 896x512; do
  HEIGHT="${SIZE%x*}"
  WIDTH="${SIZE#*x}"
  OM="$MODEL_DIR/weights/weights/onnx/modnet_${SIZE}.om"
  if ! test -s "$OM"; then
    BUILD_DIR="$(mktemp -d)"
    atc --framework=5 --model="$MODEL_DIR/weights/weights/onnx/model.onnx" \
      --output="$BUILD_DIR/modnet_${SIZE}" \
      --input_shape="input:1,3,$HEIGHT,$WIDTH" --soc_version=Ascend910B2C &&
      cp "$BUILD_DIR/modnet_${SIZE}.om" "$OM" || break
  fi
done
```

```text
weights/
  model.json  (675 bytes)
  runtime_dependencies.json  (374 bytes)
  weights/onnx/model.onnx  (25888640 bytes)
  weights/onnx/modnet_512x512.om  (16357734 bytes)
  weights/onnx/modnet_512x544.om  (16396638 bytes)
  weights/onnx/modnet_512x576.om  (16391942 bytes)
  weights/onnx/modnet_512x608.om  (16406327 bytes)
  weights/onnx/modnet_512x640.om  (16397286 bytes)
  weights/onnx/modnet_512x672.om  (16391750 bytes)
  weights/onnx/modnet_512x704.om  (16401709 bytes)
  weights/onnx/modnet_512x736.om  (16410437 bytes)
  weights/onnx/modnet_512x768.om  (16383404 bytes)
  weights/onnx/modnet_512x800.om  (16423844 bytes)
  weights/onnx/modnet_672x512.om  (16359806 bytes)
  weights/onnx/modnet_736x512.om  (16374076 bytes)
  weights/onnx/modnet_768x512.om  (16360428 bytes)
  weights/onnx/modnet_896x512.om  (16380604 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset PPM-100 --split public_eval_100 \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset PPM-100 --split public_eval_100 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
