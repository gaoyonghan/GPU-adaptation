# yolo12138__segformer-b2-human-parse-24 · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

沿用本地 Hugging Face SegFormer 权重和预处理器。模型在 NPU 上以 FP32 执行。ATR 划分是代理评测，24 类输出映射为 ATR 对照的 15 类。

前向计时只包围模型调用，并在起止处同步 NPU。预处理、输出转掩码、导出及 CPU 评分在计时范围外。

## 小样本验证

2026-12-05 在 `seg-pytorch-npu` 环境使用 `npu:0`、FP32、batch 1 和一次预热，跑通 ATR `author_seed42_holdout` 的 2 张图（`author_seed42_holdout:4565_1287`、`author_seed42_holdout:4565_2825`）。评分见 [results.json](result/run_smoke_910b_fit.GOHqwg/results.json)，前向时间见 [timing.json](result/run_smoke_910b_fit.GOHqwg/timing.json)。

## 全量运行记录

[全量结果](result/run_full_910b.LXG1Ng/results.json) · [运行环境](result/run_full_910b.LXG1Ng/environment.json) · [耗时](result/run_full_910b.LXG1Ng/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
