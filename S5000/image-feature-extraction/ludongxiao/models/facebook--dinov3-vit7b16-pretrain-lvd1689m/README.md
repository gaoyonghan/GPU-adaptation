# dinov3-vit7b16-pretrain-lvd1689m

## S5000 复现

验证数据为 ImageNet-1K val，固定数据包为 `imagenet_1k_feature_bundle_1000`，实测样本数为 1000。按[运行环境](../../environment/README.md)中的 `modern` 配置激活环境。部署根目录通过 `S5000_ASSET_ROOT` 指定，权重读取对应部署模型的 `weights/`。

```bash
# 从 Git 仓库的 S5000/ 目录执行
source image-feature-extraction/ludongxiao/environment/activate_musa.sh modern
MODEL="facebook--dinov3-vit7b16-pretrain-lvd1689m"
ASSET_MODEL="$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/models/$MODEL"
DATASET_ROOT="${S5000_DATASET_ROOT:-$S5000_ASSET_ROOT/dataset}"
MUSA_VISIBLE_DEVICES="$GPU" python "image-feature-extraction/ludongxiao/models/$MODEL/inference.py" \
  --weights "$ASSET_MODEL/weights" --bundle "$DATASET_ROOT/imagenet_1k_feature_bundle_1000" \
  --output-root result/s5000_repeat_001 --batch-size 64 --num-workers 4
```

## 权重与输入

模型来源为 https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/model-00001-of-00006.safetensors`, `weights/model-00002-of-00006.safetensors`, `weights/model-00003-of-00006.safetensors`, `weights/model-00004-of-00006.safetensors`, `weights/model-00005-of-00006.safetensors`, `weights/model-00006-of-00006.safetensors`, `weights/model.safetensors.index.json`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |

本模型输出 `pooler_output`。

默认包从 ImageNet-1K 验证集每类取一张，用 1,000 张图覆盖全部类别并控制输出和传输量。双端复现使用同一份输入包。

## 跨设备输出比较

将 A100 对同批输入生成的完整运行目录复制或挂载到评分机。第一个参数是 A100 基准运行目录，第二个参数是本次 S5000 的 `$RUN_DIR`。两个目录均须保留内部结构，包括 `summary.json`、`evaluation_config.json`、`input_manifest.jsonl`、`feature_index.jsonl` 和 `features/`。

```bash
# 从 S5000/ 执行，将 RUN_DIR 设为本模型新生成的结果目录。
BASELINE_RUN="/path/to/a100/run"
COMPARE_DIR="$RUN_DIR/compare_a100"
python -B image-feature-extraction/evaluate.py "$BASELINE_RUN" "$RUN_DIR" --strict-inputs --output-root "$COMPARE_DIR"
```

使用相同 checkpoint、样本和特征定义。`--strict-inputs` 核对有效预处理配置。处理器文件和输入张量哈希作为诊断信息。查看[任务说明](../../../README.md)了解两份运行目录的结构和评分含义。

## 验收

在比较目录的 `comparison_summary.json` 中核对 `matched_images` 等于本次预期样本数，`invalid_images` 为 0。`status: measured` 表示评分完成。若使用 `--min-cosine`，按项目约定查看阈值判定。

| 登记项 | 结果文件和字段 |
| --- | --- |
| 余弦相似度 | 比较目录的 `comparison_summary.json` → `metrics.cosine.mean` |
| L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.l2_error.mean` |
| 相对 L2 误差 | 比较目录的 `comparison_summary.json` → `metrics.relative_l2.mean` |
| 平均前向耗时（ms/图） | 两端各自运行目录的 `summary.json` → `performance.forward_mean_ms_per_image` |
