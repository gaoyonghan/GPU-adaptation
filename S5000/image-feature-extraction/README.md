# S5000 图像特征提取

模型位于 `ludongxiao/models/<model>/`。从 Git 仓库的 `S5000/` 目录运行。用[模型环境索引](ludongxiao/environment/model_environment.csv)核对 79 个模型的数据集、样本数、运行环境和实测参数，再查看对应模型的 README。

## 1. 设置资产路径和运行环境

```bash
# 将路径改成当前 S5000 主机部署目录的实际位置。
export S5000_ASSET_ROOT='/mnt/data/model inference for GPU adaptation'
export S5000_DATASET_ROOT="$S5000_ASSET_ROOT/dataset"
mthreads-gmi
GPU=0  # 换成空闲物理卡号
source image-feature-extraction/ludongxiao/environment/activate_musa.sh base
```

示例使用 `base` 配置。按[环境说明](ludongxiao/environment/README.md)选择其他配置。四个 IBM Granite 地理空间模型使用 `geo`，需设置 `S5000_GEO_ENV`。

## 2. 推理

以 ImageNet-1k 验证集的 1000 样本固定数据包和 timm ResNetV2 为例。

```bash
MODEL='timm--resnetv2_50x1_bit.goog_in21k'
MODEL_DIR="image-feature-extraction/ludongxiao/models/$MODEL"
WEIGHTS="$S5000_ASSET_ROOT/$MODEL_DIR/weights"
BUNDLE="$S5000_DATASET_ROOT/imagenet_1k_feature_bundle_1000"
TAG="s5000_$(date -u +%Y%m%dT%H%M%S_%NZ)"

MUSA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 python -B "$MODEL_DIR/inference.py" \
  --weights "$WEIGHTS" --bundle "$BUNDLE" --output-root "result/$TAG" \
  --batch-size 64 --num-workers 3
```

小样本检查可加 `--max-samples 2`。全量复现沿用模型索引中的数据包和参数。输出写入当前模型的 `result/$TAG/`。`summary.json` 中的 `performance.forward_mean_ms_per_image` 为平均单样本前向耗时，单位为毫秒。

## 3. 与 A100 结果比较

`A100_RUN` 指向同一模型同一批原图的 A100 结果目录，例如存储桶对应模型的 `result/comparison_001/a100/`。两端运行目录均应保留 `summary.json`、`evaluation_config.json`、`input_manifest.jsonl`、`feature_index.jsonl` 和 `features/`。

```bash
A100_RUN='/path/to/the/a100/run'
S5000_RUN="$MODEL_DIR/result/$TAG"
python -B image-feature-extraction/evaluate.py "$A100_RUN" "$S5000_RUN" \
  --output-root "$MODEL_DIR/result/compare_$TAG"
```

评测按样本对齐并计算余弦相似度。报告同时记录匹配样本数、有效预处理配置及输入张量差异。

## 验证记录

原 S5000 部署完成了首批 20 个及第二批 59 个模型的推理。仓库版在 S5000 上抽查了 timm ResNetV2、Microsoft RAD-DINO 和 IBM Granite Biomass，并用 timm ResNetV2 的完整 A100 和 S5000 输出验证了比较脚本。
