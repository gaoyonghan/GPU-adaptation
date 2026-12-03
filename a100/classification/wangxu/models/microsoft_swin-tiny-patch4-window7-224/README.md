# microsoft/swin-tiny-patch4-window7-224

<!-- a100-imagenet-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/microsoft_swin-tiny-patch4-window7-224'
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

- 运行目录：[`full_a100_20261127_211347_188483`](result/full_a100_20261127_211347_188483/)
- 评测范围：50,000 张图片。
- [运行摘要](result/full_a100_20261127_211347_188483/summary.json) · [评分结果](result/full_a100_20261127_211347_188483/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

- 上游模型：[Hugging Face](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224/tree/d00d478bfaf1f417d34a1186673ad4b4be264c51)
- 权重与配置：`weights/model.safetensors`、`weights/config.json`、`weights/preprocessor_config.json`
- 数据集：仓库共享的 `dataset/imagenet-1k` 验证集
- S5000 历史状态：S5000 全量推理和公共评分已完成。

## S5000 全量评测

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录执行。

    model='classification/wangxu/models/microsoft_swin-tiny-patch4-window7-224'
    run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
    python -B "$model/inference.py" --output-dir "$run" &&
    python -B classification/evaluate.py --run-dir "$run"

默认设备为 `musa:0`，评测共享 ImageNet-1K 验证集的全部 50,000 张图。
`--limit 32` 可用于试跑。在 `weights/` 下执行 `sha256sum -c model_files.sha256` 可复核权重与配置。

推理生成 `summary.json`、`predictions.csv`、`samples.csv`、`run.log` 和 `inference_output.json`。
公共评分生成 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。

本次结果适用于 MTT S5000 的 FP32、eager、batch size 32、4 个 DataLoader workers 和 1 批预热配置。
平均前向耗时按每批同步后的前向总时间除以实际测评图片数计算。

完成时间为 `2026-11-16T17:18:17+08:00`。
正式结果见 `result/full_s5000_20261116_171636_077661971/`（S5000 原运行路径）。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 80.6080% | 95.2280% | 1.0800 |


## 已知限制

Swin Tiny 使用原项目的 224 × 224 预处理。结果对应 ImageNet-1K 验证集。
