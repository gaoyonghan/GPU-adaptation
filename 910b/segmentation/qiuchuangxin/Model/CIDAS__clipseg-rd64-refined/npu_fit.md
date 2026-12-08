# CIDAS__clipseg-rd64-refined · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

`inference.py` 选择并校验 `npu:0`，使用 NPU 同步计时并记录实际设备。CLIPSeg 在 NPU 上执行前向，保留文本 token、浮点输入 dtype、原始短语提示与掩码后处理。该次验证未观察到 CUDA 专用算子替换或 NPU 算子回退。环境准备与启动方式见 [README.md](README.md)。

## 小样本验证

配置为 batch size 1、FP32、预热 1 次、CPU 线程数 4、随机种子 42。使用 PhraseCut `val` 的一个源样本，执行推理、评测包导出与独立离线评分。前向耗时为 **8.52 ms**，IoU 为 **0.796693**。

结果位于 [单样本运行记录](result/run_smoke_910b_01)。

## 全量运行记录

[全量结果](result/run_full_910b.hL4Il2/results.json) · [运行环境](result/run_full_910b.hL4Il2/environment.json) · [耗时](result/run_full_910b.hL4Il2/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
