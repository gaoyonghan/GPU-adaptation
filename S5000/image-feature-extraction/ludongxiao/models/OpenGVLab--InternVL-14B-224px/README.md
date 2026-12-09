# InternVL-14B-224px

## S5000 复现

验证数据为 COCO val2017，固定数据包为 `coco_val_bundle_1000`，实测样本数为 1000。按[运行环境](../../environment/README.md)中的 `classic` 配置激活环境。部署根目录通过 `S5000_ASSET_ROOT` 指定，权重读取对应部署模型的 `weights/`。

```bash
# 从 Git 仓库的 S5000/ 目录执行
source image-feature-extraction/ludongxiao/environment/activate_musa.sh classic
MODEL="OpenGVLab--InternVL-14B-224px"
ASSET_MODEL="$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/models/$MODEL"
DATASET_ROOT="${S5000_DATASET_ROOT:-$S5000_ASSET_ROOT/dataset}"
MUSA_VISIBLE_DEVICES="$GPU" python "image-feature-extraction/ludongxiao/models/$MODEL/inference.py" \
  --weights "$ASSET_MODEL/weights" --bundle "$DATASET_ROOT/coco_val_bundle_1000" \
  --output-root result/s5000_repeat_001 --batch-size 64 --num-workers 4
```

## 权重与输入

模型来源为 https://huggingface.co/OpenGVLab/InternVL-14B-224px

在本模型目录准备权重与配置。必要文件包括 `weights/__init__.py`, `weights/config.json`, `weights/configuration_intern_vit.py`, `weights/configuration_internvl.py`, `weights/flash_attention.py`, `weights/model-00001-of-00003.safetensors`, `weights/model-00002-of-00003.safetensors`, `weights/model-00003-of-00003.safetensors`, `weights/model.safetensors.index.json`, `weights/modeling_intern_vit.py`, `weights/modeling_internvl.py`, `weights/modeling_qllama.py`, `weights/preprocessor_config.json`, `weights/pytorch_model-00003-of-00003.bin`, `weights/pytorch_model.bin.index.json`, `weights/special_tokens_map.json`，其余文件见 assets.json。
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/coco_val_bundle_1000` |

本模型输出 `last_hidden_state`。

默认输入包包含 1,000 个样本。复现时沿用包内清单与原始文件，并把同一份输入包提供给两端。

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
