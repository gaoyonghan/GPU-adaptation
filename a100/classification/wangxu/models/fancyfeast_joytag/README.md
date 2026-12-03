# fancyfeast/joytag

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/fancyfeast_joytag'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run"
```

Danbooru2022 固定分片 `data/data-0001.zip` 的 5,000 对图像和标签，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，模型内评分输出 mAP、Micro-F1 和 Macro-F1，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_222027_974682`](result/full_a100_20261127_222027_974682/)
- 评测范围：5,000 张图片。
- [运行摘要](result/full_a100_20261127_222027_974682/summary.json) · [评分结果](result/full_a100_20261127_222027_974682/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

上游模型为 https://huggingface.co/fancyfeast/joytag 。
权重、配置和标签词表保存于 `weights/`。

## 数据集

使用仓库共享的 `dataset/danbooru2022/data/data-0001.zip`，
共 5,000 组图片和标签。固定来源与范围见数据目录的
`source_files.sha256` 和 `selection.json`。


## 预期输出

本模型的 `result/<run-id>/` 保存逐图预测分数、标注、
运行参数、计时、日志、源码快照和多标签评分结果。

## 已知限制

本次使用公开 Danbooru2022 发布版的固定分片。
评测图片与模型训练数据的重叠情况尚未独立核实。
标签映射、评分范围和缺失标注处理规则已记录于本节及运行协议。

<!-- joytag-checklist-start -->
## S5000 历史记录 · JoyTag 运行与评测记录

模型为 [`fancyfeast/joytag`](https://huggingface.co/fancyfeast/joytag/tree/6b7f16331a6ccf0fdce37d5a9564715f6e772b22)。
`weights/` 保存 `model.safetensors`、`config.json`、`top_tags.txt` 和 SHA-256 校验清单。
采用固定版本官方源码的项目内 MUSA eager 注意力适配，来源见 `inference/model_source.json`。

共享数据为 `dataset/danbooru2022/data/data-0001.zip`，本轮覆盖该分片的全部 5,000 张图片。
`inference.py` 包含 ZIP 读取、官方预处理、标签映射、推理、结果转换和项目内评分调用。

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录运行。

    python -B classification/wangxu/models/fancyfeast_joytag/inference.py

默认使用 `musa:0`，可通过 `--device` 指定卡号。复核已有预测时运行。

    python -B classification/wangxu/models/fancyfeast_joytag/inference/evaluate_multilabel.py --run-dir classification/wangxu/models/fancyfeast_joytag/result/full_s5000_20261126_113204_397923698

结果输出到 `result/<run-id>/`，包含 `summary.json`、`run.log`、`samples.json`、`labels.json`、
`predictions.npy`、`protocol.json`、`metrics.json`、`inference_output.json` 和 `source/` 源码快照。

本项目采用用户批准的项目内多标签评分约定。Micro-F1 覆盖全部 5,813 个模型标签，
mAP 和 Macro-F1 覆盖本轮有正例的标签，阈值固定为分数大于 0.4。
词表内未标注项按负例处理，词表外源标签排除并记录数量。数据标签可能漏标，
本分片与训练数据的重叠情况尚未独立核实。

正式配置为 FP32、eager、batch size 32、4 个加载进程、CPU 两类线程各 1、预热 1 批，
关闭 AMP/TF32。前向计时在每批前后同步 GPU，排除预热、数据处理、传输、后处理和评分。

完成时间为 `2026-11-26T11:36:20.785695+08:00`，实际设备为 `MTT S5000 (musa:0)`。
正式结果见 `result/full_s5000_20261126_113204_397923698/`（S5000 原运行路径）。

| mAP | Micro-F1 | Macro-F1 | 平均前向（ms/张） |
|---:|---:|---:|---:|
| 0.487573 | 0.616358 | 0.438586 | 9.4746 |
<!-- joytag-checklist-end -->
