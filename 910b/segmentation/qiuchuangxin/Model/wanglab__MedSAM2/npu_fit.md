# wanglab__MedSAM2 · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。MedSAM2 使用本地 checkpoint，视频传播和前向计时同步切换为 NPU。使用独立环境补齐 Hydra、iopath 和 SimpleITK。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `subgroup_testing:patient0027_2CH` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.kYdCZN/`。

CAMUS 序列包含 20 帧，沿用 ED 真值掩码作为提示，评测 ES 帧。前向耗时为各模型组件在单序列内的调用总和。

## 全量运行记录

[全量结果](result/run_full_910b.xW4MIE/results.json) · [运行环境](result/run_full_910b.xW4MIE/environment.json) · [耗时](result/run_full_910b.xW4MIE/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
