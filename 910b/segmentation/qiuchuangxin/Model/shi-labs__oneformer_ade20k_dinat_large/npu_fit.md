# shi-labs__oneformer_ade20k_dinat_large · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。用 PyTorch 的索引、乘加和归约替换 NATTEN 的邻域注意力，保留 dilation 和相对位置偏置。算子在输入张量所在设备执行。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `validation:ADE_val_00000001` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.7tcprd/`。

## 全量运行记录

[全量结果](result/run_full_910b.a0Jmoa/results.json) · [运行环境](result/run_full_910b.a0Jmoa/environment.json) · [耗时](result/run_full_910b.a0Jmoa/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
