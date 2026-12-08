# OBA-Research__vaas · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。ViT 加载前显式选择 eager 注意力，适配 Transformers 4.51.3 并保留注意力输出。计时在 NPU 同步，记录两个模型组件前向。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `full_public_evaluation_corpus:au:Au_ani_00001` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.URticy/`。

## 全量运行记录

[全量结果](result/run_full_910b.DRVH65/results.json) · [运行环境](result/run_full_910b.DRVH65/environment.json) · [耗时](result/run_full_910b.DRVH65/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
