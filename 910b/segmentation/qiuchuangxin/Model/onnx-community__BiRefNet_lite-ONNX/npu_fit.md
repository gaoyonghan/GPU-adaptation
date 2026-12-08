# onnx-community__BiRefNet_lite-ONNX · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

将 batch_dims=2 的 GatherND 改写为带显式批次坐标的 GatherND。 使用 ATC 编译并通过 ACL 执行 OM，预处理和评分沿用原流程。

单样本推理与评分完成，IoU 为 0.966406，前向 68.70 ms。结果在 `result/run_smoke_910b.BUBrhB/`。

## 全量运行记录

[全量结果](result/run_full_910b.CwVzUZ/results.json) · [运行环境](result/run_full_910b.CwVzUZ/environment.json) · [耗时](result/run_full_910b.CwVzUZ/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
