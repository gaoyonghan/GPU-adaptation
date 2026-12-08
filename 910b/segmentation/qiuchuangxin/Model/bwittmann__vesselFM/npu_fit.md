# bwittmann__vesselFM · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

`inference.py` 的实际主入口选用 `npu:0`，注册 `torch_npu` 并检查设备可用性。设备同步和执行环境记录改为 NPU。沿用模型权重、数据协议和本地 CPU 评分入口。

## 算子和模型改动

NumPy 分位数归一化后显式将输入转换为 FP32，再传入 3D DynUNet，修复 NPU 的 Double 输入和 Float 权重不匹配。MONAI 的 3D 滑窗与原始体数据轴序沿用既有实现。前向耗时是每个源体数据内的网络窗口前向合计。此样本未观察到 CUDA 专用算子。

## 小样本验证

使用原始数据样本和固定划分清单，执行设备为 `npu:0`，精度设置为 `fp32`。一个 OCTA NIfTI 体数据，评分包导出 160 个二维切片。

已完成推理、评测包导出和离线评分。结果位于 `result/run_smoke_910b_02/results.json`，该目录同时保存环境、耗时和运行日志。当前验证范围为一个源样本。

## 全量运行记录

[全量结果](result/run_full_910b.pQgNc4/results.json) · [运行环境](result/run_full_910b.pQgNc4/environment.json) · [耗时](result/run_full_910b.pQgNc4/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
