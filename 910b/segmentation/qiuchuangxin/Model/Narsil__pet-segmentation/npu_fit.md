# Narsil__pet-segmentation · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

原始 HDF5 权重与 keras-io__semantic-segmentation 的文件 SHA-256 一致。复用已编译的 FP32 OM，其副本和图导出工具均放在本模型目录。使用 TensorFlow 在 CPU 上预处理和 ACL 在 910B 上执行模型。

Oxford-IIIT-Pet test 单样本推理、导出和评分通过。结果见 `result/run_smoke_910b_npu/`。

## 全量运行记录

[全量结果](result/run_full_910b.OAp9ON/results.json) · [运行环境](result/run_full_910b.OAp9ON/environment.json) · [耗时](result/run_full_910b.OAp9ON/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
