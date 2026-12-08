# onnx-community__BEN2-ONNX · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

将 com.microsoft 的 MultiHeadAttention 展开为标准 ONNX 注意力运算。 使用 ATC 编译并通过 ACL 执行 OM，预处理和评分沿用原流程。

单样本推理与评分完成，IoU 为 0.942907，前向 39.85 ms。结果在 `result/run_smoke_910b.T4HwW3/`。

## 全量运行记录

[全量结果](result/run_full_910b.LbQofj/results.json) · [运行环境](result/run_full_910b.LbQofj/environment.json) · [耗时](result/run_full_910b.LbQofj/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
