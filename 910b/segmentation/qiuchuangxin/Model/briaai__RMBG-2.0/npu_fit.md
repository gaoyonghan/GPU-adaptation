# briaai__RMBG-2.0 · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

`inference.py` 在 `npu:0` 上执行 BiRefNet 前向，并使用 NPU 同步进行计时。输入预处理、掩码后处理和离线评分沿用模型现有协议。环境准备与启动命令见 [README.md](README.md)。

## 可变形卷积

BiRefNet 的可变形卷积在 NPU 输入上显式调用 `torch_npu.npu_deformable_conv2d`。入口将 Torchvision 交错排列的 `(dy, dx)` 通道重排为昇腾接口需要的 `dx`、`dy`、`mask` 布局，使用原有卷积权重、偏置、步长、填充和调制掩码。

## 小样本验证

正式入口在 `npu:0` 上使用 FP32 和 `torch_npu 2.7.1.post2`，预热两次后完成一张 DIS5K `DIS-TE1` 图像的推理、评测包导出与评分。该次前向耗时 **269.88 ms**，对真值的 IoU 为 **0.99482446**。

结果和日志位于 [result/run_smoke_910b_dcn](result/run_smoke_910b_dcn)。验证范围为单样本。

## 全量运行记录

[全量结果](result/run_full_910b.IRkbkR/results.json) · [运行环境](result/run_full_910b.IRkbkR/environment.json) · [耗时](result/run_full_910b.IRkbkR/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
