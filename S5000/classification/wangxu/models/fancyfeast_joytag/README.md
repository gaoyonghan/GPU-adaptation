# fancyfeast/joytag

## 权重

上游模型为 https://huggingface.co/fancyfeast/joytag 。
权重、配置和标签词表保存于 `weights/`。

## 数据集

使用仓库共享的 `dataset/danbooru2022/data/data-0001.zip`，
共 5,000 组图片和标签。固定来源与范围见数据目录的
`source_files.sha256` 和 `selection.json`。

## 运行命令

推理入口已接入。后续从仓库根目录运行本模型的 `inference.py`，
入口包含数据读取、预处理、标签映射、推理及项目内多标签评分。

## 预期输出

本模型的 `result/<run-id>/` 保存逐图预测分数、标注、
运行参数、计时、日志、源码快照和多标签评分结果。

## 已知限制

本次使用公开 Danbooru2022 发布版的固定分片。
评测图片与模型训练数据的重叠情况尚未独立核实。
标签映射、评分范围和缺失标注处理规则已记录于本节及运行协议。

<!-- joytag-checklist-start -->
## JoyTag 运行与评测记录

模型为 [`fancyfeast/joytag`](https://huggingface.co/fancyfeast/joytag/tree/6b7f16331a6ccf0fdce37d5a9564715f6e772b22)。
`weights/` 保存 `model.safetensors`、`config.json`、`top_tags.txt` 和 SHA-256 校验清单。
采用固定版本官方源码的项目内 MUSA eager 注意力适配，来源见 `inference/model_source.json`。

共享数据为 `dataset/danbooru2022/data/data-0001.zip`，本轮覆盖该分片的全部 5,000 张图片。
`inference.py` 包含 ZIP 读取、官方预处理、标签映射、推理、结果转换和项目内评分调用。

按[环境说明](../../environment/README.md)激活 `wangxu_musa`，从仓库根目录运行。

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
正式结果见 [`result/full_s5000_20261126_113204_397923698/`](result/full_s5000_20261126_113204_397923698/)。

| mAP | Micro-F1 | Macro-F1 | 平均前向（ms/张） |
|---:|---:|---:|---:|
| 0.487573 | 0.616358 | 0.438586 | 9.4746 |
<!-- joytag-checklist-end -->
