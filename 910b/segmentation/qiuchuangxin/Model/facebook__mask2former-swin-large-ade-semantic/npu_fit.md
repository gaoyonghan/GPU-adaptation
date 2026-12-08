# facebook__mask2former-swin-large-ade-semantic · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

## 改动

使用 seg-pytorch-npu 环境、Transformers 4.51.3 和本地模型权重。推理入口默认选择 Ascend NPU，并在前向计时前后同步设备。ADE20K 路径的显存统计使用 NPU 接口。模型走 Transformers 的 Swin 及分割头，单样本运行未发现需要替换的 CUDA 专用算子。导出和评分在 CPU 上运行。

沿用 ADE20K 语义分割 评测口径和 FP32 精度。

## 小样本验证

在 Ascend910B2C 上使用本地已暂存的数据根，样本为 `validation:ADE_val_00000001`。batch size 1，预热 1 次，4 个 CPU 线程，随机种子 42。推理、COCO 包导出和评分均完成。

运行目录为 `result/run_smoke_910b.waYoSz/`。mIoU 为 0.7140，同步后的单图前向耗时为 133.33 ms。该记录用于冒烟验证。

## 全量运行记录

[全量结果](result/run_full_910b.ljwcu1/results.json) · [运行环境](result/run_full_910b.ljwcu1/environment.json) · [耗时](result/run_full_910b.ljwcu1/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
