# dima806/facial_emotions_image_detection

<!-- a100-face-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/dima806_facial_emotions_image_detection'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

FER2013 PrivateTest 共 3,589 张，使用 `dataset/FER2013/fer2013.csv`，按 S5000 正式运行顺序处理完整划分。输入与标签由模型入口校验。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Top-1 和 Top-5，`summary.json` 记录平均前向耗时。
<!-- a100-face-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_215127_055203`](result/full_a100_20261127_215127_055203/)
- 评测范围：3,589 张图片。
- [运行摘要](result/full_a100_20261127_215127_055203/summary.json) · [评分结果](result/full_a100_20261127_215127_055203/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

上游来源为 https://huggingface.co/dima806/facial_emotions_image_detection 。
权重与官方配置放入本模型的 `weights/`。

## 数据集

FER2013。使用 dataset/FER2013/fer2013.csv，保留原始 Usage 划分和7类表情标签。


## 预期输出

推理生成标准分类结果，保存到本模型的 `result/<run-id>/`，
再通过仓库公共 `classification/evaluate.py` 评分。

## 已知限制

需核对数据集标签与模型输出的对应关系，推理和评分待验证。

<!-- face-checklist-start -->
## 权重与数据集

上游模型为 [dima806/facial_emotions_image_detection](https://huggingface.co/dima806/facial_emotions_image_detection/tree/747cf16692eea925b54b7b543cf436848128b68d)，
固定提交为 `747cf16692eea925b54b7b543cf436848128b68d`。权重及配置位于 `weights/`，校验清单为 `weights/model_files.sha256`。

使用仓库共享的 `dataset/FER2013/fer2013.csv`，
评测划分为 `PrivateTest`，共 3589 张、7 类。
`inference.py` 包含原始数据读取、RGB 转换、官方预处理、标签映射和标准结果转换。

## S5000 历史记录 · 运行命令

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录执行。

    model='classification/wangxu/models/dima806_facial_emotions_image_detection'
    run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
    python -B "$model/inference.py" --output-dir "$run" &&
    python -B classification/evaluate.py --run-dir "$run"

默认使用 `musa:0` 和上述完整划分。增加 `--limit 32` 可进行功能检查。

## 预期输出

`result/<run-id>/` 保存 `summary.json`、`samples.csv`、`predictions.csv`、
`run.log`、运行源码快照和 `inference_output.json`。
公共评分器读取 `standardized_classification/`，
生成 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。

## S5000 历史记录 · 已知限制

本次结果采用 MTT S5000、FP32、eager、batch size 32、4 个加载进程、
CPU intra-op/inter-op 各 1、预热 1 批，关闭 AMP 和 TF32。
前向计时在每批前向前后同步 GPU，排除预热、数据处理和传输。
结果对应上述公开划分，模型训练数据与评测数据的重叠情况尚未独立核实。

## S5000 历史记录 · 已核验的全量结果

完成时间为 `2026-11-26T10:18:52.806452+08:00`。
结果见 `result/full_s5000_20261126_101821_252284413/`（S5000 原运行路径）。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 88.3812% | 99.6935% | 2.0692 |
<!-- face-checklist-end -->
