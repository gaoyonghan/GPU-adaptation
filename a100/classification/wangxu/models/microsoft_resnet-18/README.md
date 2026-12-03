# microsoft/resnet-18

<!-- a100-imagenet-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/microsoft_resnet-18'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

ImageNet-1K 50,000 张按固定 CSV 顺序推理。逐图 SHA-256 在实际读图时计算。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Top-1 和 Top-5，`summary.json` 记录平均前向耗时。
<!-- a100-imagenet-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_183152_642478`](result/full_a100_20261127_183152_642478/)
- 评测范围：50,000 张图片。
- [运行摘要](result/full_a100_20261127_183152_642478/summary.json) · [评分结果](result/full_a100_20261127_183152_642478/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

- 模型版本：`65a5785d9156231087c481e0c7dd33a5ff6f7e3e`
- 权重和配置：`weights/model.safetensors`、`weights/config.json`、`weights/preprocessor_config.json`
- 评测数据集：仓库根目录下的 `dataset/imagenet-1k/`
- S5000 历史状态：S5000 全量推理和评分已完成。

<!-- s5000-model-doc:start -->
## 权重

模型为 [`microsoft/resnet-18`](https://huggingface.co/microsoft/resnet-18/tree/65a5785d9156231087c481e0c7dd33a5ff6f7e3e)，固定提交 `65a5785d9156231087c481e0c7dd33a5ff6f7e3e`。将以下文件放入本模型的 `weights/`。

- `config.json`
- `model.safetensors`
- `preprocessor_config.json`

`weights/model_files.sha256` 记录来源和校验值。在模型的 `weights/` 目录运行 `sha256sum -c model_files.sha256` 可复核文件。

## 数据集

使用仓库根目录下的 ImageNet-1K 验证集，共 50,000 张。模型使用随权重提供的预处理配置，模型输入形状为 `3 × 224 × 224`（通道、高、宽）。

- 图片为 `dataset/imagenet-1k/val/`。
- 样本与类别索引为 `dataset/imagenet-1k/hf_labels.csv`。
- 类别顺序为 `dataset/imagenet-1k/imagenet1k_synsets.txt`。


## 预期输出

- `result/<run-id>/summary.json` 和 `run.log` 记录推理状态、配置和前向时间。
- `samples.csv`、`predictions.csv` 和 `evaluator_source.py` 记录样本、逐图结果和运行源码。
- `inference_output.json` 与 `standardized_classification/` 下的预测、标注和协议供公共评分器读取。
- 评分生成 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。

## S5000 历史记录 · 已知限制

下方历史记录对应 S5000 基线。报告中的平均前向时间采用 FP32、eager、batch size 32 和预热 1 批。计时在每批前向前后同步 MUSA，按实际评测图片数计算。`--limit` 结果用于功能检查。

## S5000 历史记录 · 已核验的全量结果

完成时间为 `2026-11-16T12:54:45.567857+08:00`。结果目录为 `result/full_s5000_20261116_125300_982928345/`（S5000 原运行路径），指标已用公共评分器核对。

| 平台 | Top-1 | Top-5 | 平均前向（ms/张） |
|---|---:|---:|---:|
| S5000 | 69.6100% | 89.0960% | 0.2211 |
<!-- s5000-model-doc:end -->
