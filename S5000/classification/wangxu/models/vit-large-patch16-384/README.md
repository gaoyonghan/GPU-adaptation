# vit-large-patch16-384

<!-- s5000-model-doc:start -->
## 权重

模型为 [`google/vit-large-patch16-384`](https://huggingface.co/google/vit-large-patch16-384/tree/4b143e77059a54c70b348a76677ab9946f584e13)，固定提交 `4b143e77059a54c70b348a76677ab9946f584e13`。将以下文件放入本模型的 `weights/`。

- `config.json`
- `preprocessor_config.json`
- `pytorch_model.bin`

`weights/model_files.sha256` 记录来源和校验值。在模型的 `weights/` 目录运行 `sha256sum -c model_files.sha256` 可复核文件。

## 数据集

使用仓库根目录下的 ImageNet-1K 验证集，共 50,000 张。模型使用随权重提供的预处理配置，模型输入形状为 `3 × 384 × 384`（通道、高、宽）。

- 图片为 `dataset/imagenet-1k/val/`。
- 样本与类别索引为 `dataset/imagenet-1k/hf_labels.csv`。
- 类别顺序为 `dataset/imagenet-1k/imagenet1k_synsets.txt`。

## 运行命令

在 S5000 上按[环境说明](../../environment/README.md)激活 `wangxu_musa` 并配置 MUSA 动态库路径。从仓库根目录执行。

```bash
model_dir='classification/wangxu/models/vit-large-patch16-384'
run="$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

全量运行使用默认的 50,000 张范围。增加 `--limit 32` 可验证新版推理和评分入口。

## 预期输出

- `result/<run-id>/summary.json` 和 `run.log` 记录推理状态、配置和前向时间。
- `samples.csv`、`predictions.csv` 和 `evaluator_source.py` 记录样本、逐图结果和运行源码。
- `inference_output.json` 与 `standardized_classification/` 下的预测、标注和协议供公共评分器读取。
- 评分生成 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。

## 已知限制

本文的运行命令针对 S5000 的 MUSA 环境。报告中的平均前向时间采用 FP32、eager、batch size 32 和预热 1 批。计时在每批前向前后同步 MUSA，按实际评测图片数计算。`--limit` 结果用于功能检查。

## 已核验的历史全量结果

完成时间为 `2026-11-09T23:35:28.189258+08:00`。结果目录为 [`result/eval_s5000_20261109_231659_855612261/`](result/eval_s5000_20261109_231659_855612261/)，迁移后使用公共评分器复核。

| 平台 | Top-1 | Top-5 | 平均前向（ms/张） |
|---|---:|---:|---:|
| S5000 | 84.9620% | 97.3960% | 21.0627 |
<!-- s5000-model-doc:end -->
