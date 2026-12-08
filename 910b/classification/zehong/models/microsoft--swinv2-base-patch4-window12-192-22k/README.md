# microsoft--swinv2-base-patch4-window12-192-22k · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="microsoft--swinv2-base-patch4-window12-192-22k"
MODEL_DIR="$PROJECT_ROOT/classification/zehong/models/$MODEL"
ENV_DIR="$ENV_ROOT/shared/npu-m07-classification"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/ILSVRC___imagenet-1k"
```

`CANN_ENV` 指向当前容器的 CANN 初始化脚本；已有环境直接复用，不需要解包或重新安装。环境及其共享基础环境须保留项目内的相对布局，详见环境说明。

## 2. 加载并激活环境

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

## 模型资产与数据协议

模型来源为 https://huggingface.co/microsoft/swinv2-base-patch4-window12-192-22k

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/preprocessor_config.json`, `weights/pytorch_model.bin`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 本页命令使用的位置 |
| --- | --- |
| `--weights` | `$WEIGHTS` |
| `--dataset-root` | `$DATASET_PATH` |



## 3. 推理

数据放在其他挂载位置时，在推理命令中使用 `--dataset-root "/path/to/data"` 指向实际数据位置。 权重位于其他位置时可用 `--weights` 指定实际路径。

激活对应环境后，从本模型目录运行。

```bash
mkdir -p "$RESULT_ROOT"
RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")"
RUN_DIR="$RUN_BASE/inference"
cd "$MODEL_DIR"
python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --output-root "$RUN_DIR"
```

示例在模型 result/ 下创建独立运行目录。需要保留结果时，把 `$RUN_DIR` 设置为任意可写位置下尚未创建的目录。完整参数见 `python inference.py --help`。

完整数据推理省略 --max-samples，功能检查可加 --max-samples 1。

## 4. 评分

在本模型目录执行，使用分类任务已有的公共评分器。

```bash
python "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

推理输出包含 inference_output.json 和 scoring_bundle。评分结果见 evaluation_summary.json 与评分包内的 metrics.json。
数据划分和标签映射保留模型实现中的协议，具体限制见 assets.json 与 inference/ 内的实现。


## ImageNet-1K restricted scoring

The original 21,841-way head is unchanged. After forward timing ends, select the 1,000 columns in official map22kto1k.txt order. GT and predictions use ImageNet-1K indices. This reports restricted_1k_top1_accuracy through the standard evaluator accuracy field, not 22K-open-set accuracy. Full validation requires exactly 50,000 images from one canonical snapshot.

```bash
python -B inference.py --output-root "$MODEL_DIR/result/restricted_1k_001"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$MODEL_DIR/result/restricted_1k_001"
```


## Metric provenance and reproducible protocol

- Checkpoint: microsoft/swinv2-base-patch4-window12-192-22k, original 21,841-way classification head. No retraining or head replacement.
- Dataset: ImageNet-1K validation, 50,000 images, GT indices 0..999. This is not an ImageNet-22K image dataset. Default: $DATA_ROOT/ILSVRC___imagenet-1k. Select one complete Arrow snapshot; do not concatenate duplicate/incomplete caches.
- Mapping: inference/map22kto1k.txt, from https://github.com/microsoft/Swin-Transformer/blob/main/data/map22kto1k.txt . Entry i selects the checkpoint output column corresponding to ImageNet-1K label i. Mapping is fixed for all images and independent of each image's GT.
- Prediction: logits_1k = logits_22k[:, mapping]; argmax(logits_1k) is compared against original 1K GT. No per-image GT filtering. The output tensor saved by this entry is the selected 1K logits.
- Primary metric: ImageNet-1K restricted Top-1. Public evaluate.py reports it as accuracy/top1_accuracy; Top-5 uses the same 1K candidates. protocol.json records the candidate space and mapping checksum. This is NOT 22K-open-set Top-1.
- Historical reference only: the old NPU run reported open-set Top-1=55.508% and restricted Top-1=82.442% on the same 50,000 images. These are different decision spaces, not a GPU/NPU precision gap. A new run must be scored; historical values are not guaranteed outputs.
- Timing: original full model forward uses device events. Selecting 1K columns and generating predictions happen after the forward event ends. Read forward_ms_per_image from inference_summary.json, not from offline scoring.
- Outputs: inference_output.json, logits.npy, predictions.csv, batch_timings.csv and scoring_bundle/{annotations,predictions,protocol}.json. Offline evaluation writes evaluation_summary.json and scoring_bundle/metrics.json.

Run from this model directory after activating the environment documented above:

```bash
python -B inference.py --dataset-root "$DATA_ROOT/ILSVRC___imagenet-1k" --output-root "$MODEL_DIR/result/restricted_1k_001"
python -B "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$MODEL_DIR/result/restricted_1k_001"
```

For a functional check add --max-samples 1 and choose another output directory. A single sample does not establish full-set accuracy. Existing result directories are never overwritten.

## 5. 验收

检查 `inference_output.json` 与 `evaluation_summary.json` 的完成状态，并核对评测样本数符合本次运行范围。评分包的 `metrics.json` 记录Top-1 准确率 `metrics.top1_accuracy`。平均前向耗时取本次推理的 `inference_summary.json` 中 `forward_ms_per_image`，单位为 ms/图。较早的结果目录若只有评分包，需使用带计时代码的新推理结果登记延时。
