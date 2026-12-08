# joelseytre__toonout · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。BiRefNet 解码器原先调用 torchvision::deform_conv2d，910B 实测回退到 CPU。当前 NPU 路径改用 torch_npu.npu_deformable_conv2d，将交错的 dy/dx 重排为 dx、dy、mask，保持原权重、步幅和 padding。修改后冒烟日志未再报告该回退。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `validation:validation_generations_20250515_action/0.5_drinking-a-glass-of-water_4784278a-0ebe-4dd0-8bad-343b4cb1df3e.png` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.WxISvA/`。

## 全量运行记录

[全量结果](result/run_full_910b.LsA5JN/results.json) · [运行环境](result/run_full_910b.LsA5JN/environment.json) · [耗时](result/run_full_910b.LsA5JN/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
