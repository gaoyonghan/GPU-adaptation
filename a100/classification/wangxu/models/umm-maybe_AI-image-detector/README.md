# umm-maybe/AI-image-detector

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/umm-maybe_AI-image-detector'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

CIFAKE 完整 test 划分 20,000 张，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Accuracy（Top-1）、artificial 的 Precision 和 Recall，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_223048_007664`](result/full_a100_20261127_223048_007664/)
- 评测范围：20,000 张图片。
- [运行摘要](result/full_a100_20261127_223048_007664/summary.json) · [评分结果](result/full_a100_20261127_223048_007664/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

来源为 https://huggingface.co/umm-maybe/AI-image-detector 。
官方配置和 pytorch_model.bin 放在 weights/，校验清单为 model_files.sha256。

## 数据集

使用仓库 dataset/CIFAKE/ 中的完整 test 划分，共 20,000 张。
FAKE 映射到 artificial=0，REAL 映射到 human=1。


## 预期输出

生成逐图预测、样本清单、运行日志、summary.json、源码快照和标准评分包。
报告 Accuracy、Precision、Recall、平均前向耗时。
Precision 和 Recall 以 artificial=0 为正类。

## 已知限制

模型面向艺术图像，CIFAKE 为 32×32 自然图像，本项目报告跨数据集评测结果。
原权重训练图片与本评测集的重叠情况尚未独立核实。

<!-- ai-detector-checklist-start -->
## S5000 历史记录 · 模型运行与验收记录

模型为 [`umm-maybe/AI-image-detector`](https://huggingface.co/umm-maybe/AI-image-detector/tree/c7e223baf11bc40528af364ba7bdea030ef42f9e)，
权重与配置保存在 `weights/`，包含 `config.json`、`preprocessor_config.json` 和 `pytorch_model.bin`。

共享数据为 `dataset/CIFAKE/test-00000-of-00001.parquet`，覆盖测试集全部 20,000 张，
FAKE 和 REAL 各 10,000 张。模型标签为 `0=artificial`、`1=human`，AI 为正类。
`inference.py` 包含数据核验、图片读取、官方预处理、标签映射、推理和标准分类结果转换。

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录运行。

    model='classification/wangxu/models/umm-maybe_AI-image-detector'
    run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
    python -B "$model/inference.py" --output-dir "$run" &&
    python -B classification/evaluate.py --run-dir "$run"

默认设备为 `musa:0`，可通过 `--device` 指定卡号。输出保存到本模型的 `result/<run-id>/`，
包含 `summary.json`、`samples.csv`、`predictions.csv`、日志、运行源码快照、
`inference_output.json` 与 `standardized_classification/`。公共评分器生成
`evaluation_summary.json` 和 `standardized_classification/metrics.json`。

本次采用 FP32、eager、batch size 32、4 个加载进程、CPU 两类线程各 1、预热 1 批，
关闭 AMP/TF32。每批前向前后同步 GPU，计时排除预热、读图、预处理、传输和后处理。
Top-5 在二分类中标记为不适用。公共评分的 `per_class` 中 id=0 的 Precision/Recall
对应 AI 正类，宏平均字段表示两类的平均值。

CIFAKE 原图为 32×32，本模型主要面向艺术图像。结果对应 CIFAKE 跨数据集测试，
训练数据与测试图片的重叠情况尚未独立核实。

完成时间为 `2026-11-26T12:50:48.881090+08:00`。实际设备为 `MTT S5000 (musa:0)`。
正式结果见 `result/full_s5000_20261126_124931_224610902/`（S5000 原运行路径）。

| Accuracy（Top-1） | 平均前向（ms/张） |
|---:|---:|
| 57.9000% | 2.6342 |
<!-- ai-detector-checklist-end -->
