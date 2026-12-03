# google/mobilenet_v2_1.0_224

<!-- a100-imagenet-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/google_mobilenet_v2_1.0_224'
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

- 运行目录：[`full_a100_20261127_212019_635774`](result/full_a100_20261127_212019_635774/)
- 评测范围：50,000 张图片。
- [运行摘要](result/full_a100_20261127_212019_635774/summary.json) · [评分结果](result/full_a100_20261127_212019_635774/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

- 上游模型：[Hugging Face](https://huggingface.co/google/mobilenet_v2_1.0_224/tree/75e607b00aeae1297cc89d026a118bce012f5c5a)
- 权重与配置：`weights/model.safetensors`、`weights/config.json`、`weights/preprocessor_config.json`
- 数据集：仓库共享的 ImageNet-1K 验证集，共 50,000 张
- 评分映射：排除模型第 0 类 `background`，将模型类别 `1–1000` 映射到数据集类别 `0–999`
- S5000 历史状态：S5000 全量推理和公共评分已完成

## S5000 全量评测

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录执行。

    model='classification/wangxu/models/google_mobilenet_v2_1.0_224'
    run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
    python -B "$model/inference.py" --output-dir "$run" &&
    python -B classification/evaluate.py --run-dir "$run"

默认设备为 `musa:0`，默认评测全部 50,000 张验证图。`--limit 32` 可用于试跑。
推理生成 `summary.json`、`samples.csv`、`predictions.csv`、`run.log` 和 `inference_output.json`。
公共评分生成 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。

模型按随权重提供的配置预处理图像，输入为 224×224。正式结果采用
FP32、eager、batch size 32、4 个 DataLoader workers 和 1 批预热。
平均前向耗时按每批前向前后同步的计时结果除以实际评测图片数计算。

完成时间为 `2026-11-16T17:50:03+08:00`。
正式结果见 `result/full_s5000_20261116_174828_334436760/`（S5000 原运行路径）。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 71.4800% | 90.2820% | 0.3496 |


## 已知限制

模型输出 1,001 个分类分数。按 S5000 口径，在排名前去掉背景分数。
