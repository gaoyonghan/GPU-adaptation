# nvidia__NV-Segment-CT · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

使用 seg-vista-npu 和 MONAI 1.4.0 加载 VISTA3D。沿用 FP16 autocast、128³ 滑窗、滑窗 batch size 1 和 0.625 重叠率。前向计时在 NPU 上同步，按原始体积汇总滑窗模型调用。数据读入和评分使用 CPU。

MSD Task09 样本 `testing:spleen_44` 的推理、导出与评分通过，共导出 92 个二维评测单元。日志未出现 CPU 算子回退告警。结果位于 `result/run_smoke_910b.tOIVji/`。

## 全量运行记录

[全量结果](result/run_full_910b.FqgPGx/results.json) · [运行环境](result/run_full_910b.FqgPGx/environment.json) · [耗时](result/run_full_910b.FqgPGx/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
