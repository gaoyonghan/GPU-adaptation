# ibm-granite__granite-geospatial-uki-flooddetection · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。复用带 TerraTorch 1.2.11 的 `npu-m04-feature5`。按当前接口从 checkpoint 恢复辅助头配置并严格加载权重，再把模型移到 NPU。保留九波段处理流程。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `holdout:EMSR407_AOI_3_2019-11-14_tile_0_2` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.6neAAz/`。

## 全量运行记录

[全量结果](result/run_full_910b.NEu2WR/results.json) · [运行环境](result/run_full_910b.NEu2WR/environment.json) · [耗时](result/run_full_910b.NEu2WR/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
