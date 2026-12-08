# itsomk--chexpert-densenet121 · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="itsomk--chexpert-densenet121"
MODEL_DIR="$PROJECT_ROOT/classification/zehong/models/$MODEL"
ENV_DIR="$ENV_ROOT/shared/npu-m07-classification"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/chexpert"
```

`CANN_ENV` 指向当前容器的 CANN 初始化脚本；已有环境直接复用，不需要解包或重新安装。环境及其共享基础环境须保留项目内的相对布局，详见环境说明。

## 2. 加载并激活环境

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

[中文](README.md) | [English](README.en.md)

# itsomk/chexpert-densenet121

## 模型与资产

模型来源：https://huggingface.co/itsomk/chexpert-densenet121。入口在加速卡上离线推理，保存预测后由独立 CPU 评分器计算精度。

在 `weights/` 准备 [assets.json](assets.json) 中列出的权重与配置。数据默认位置为 `$DATA_ROOT/chexpert/`，包含 CheXpert-v1.0-small 的完整验证划分：`valid.csv` 和其引用的 234 张 `valid/<patient>/<study>/<image>.jpg`。CSV 中的 `CheXpert-v1.0-small/` 前缀由加载器去除后定位图像，不修改原 CSV。数据按其访问条款单独获取，权重和数据不随代码发布。


## 3. 推理

数据放在其他挂载位置时，在推理命令中使用 `--dataset-root "/path/to/data"` 指向实际数据位置。 权重位于其他位置时可用 `--weights` 指定实际路径。

激活环境后，从本模型目录运行完整验证集：

```bash
mkdir -p "$RESULT_ROOT"
RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")"
RUN_DIR="$RUN_BASE/inference"
cd "$MODEL_DIR"
python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --output-root "$RUN_DIR"
```

相对输入、输出路径均以模型目录为准。需保留结果时，可将 `$RUN_DIR` 设置为任意可写位置下尚未创建的目录。默认 FP32、batch size 64、workers 8、预热 3 次，不回退 CPU。单样本检查使用 `--max-samples 1`。前向耗时由设备事件测量，排除预处理、传输、预热、sigmoid 与离线评分。

## 离线评分

使用 **evaluate_chexpert_auroc.py**，不能使用单分类的 `evaluate.py`。在本模型目录执行：

```bash
python -B "$PROJECT_ROOT/classification/evaluate_chexpert_auroc.py" --run-dir "$RUN_DIR"
```

评分只读取 `inference_output.json` 和 `scoring_bundle/` 内的 `annotations.json`、`predictions.json`、`protocol.json`，不加载模型或图像。输出为 `evaluation_summary.json` 与 `scoring_bundle/metrics.json`。迁移结果时应保留整个运行目录。

14 个输出沿用上游模型卡顺序。图像转 RGB、双线性缩放到 224×224、ToTensor、ImageNet mean/std；权重严格检查全部键。空 GT 和不确定值 -1 按 U-Zeros 置 0。AUROC 对 sigmoid 概率评分，不做阈值化；仅有正、负两类 GT 的标签可计算。单一 GT 类别标为 null，不进入 `mean_auroc_over_available_labels`。234 张验证集的 Fracture 没有阳性样本，因此报告 13 个有效标签的均值。该指标不是官方五病种均值，也不等同于模型卡其他划分的分数。

## 5. 验收

检查 `inference_output.json` 与 `evaluation_summary.json` 的完成状态，并核对评测样本数符合本次运行范围。评分包的 `metrics.json` 记录有效标签平均 AUROC `metrics.mean_auroc_over_available_labels`，同时核对 `available_label_count`。平均前向耗时取本次推理的 `inference_summary.json` 中 `forward_ms_per_image`，单位为 ms/图。较早的结果目录若只有评分包，需使用带计时代码的新推理结果登记延时。
