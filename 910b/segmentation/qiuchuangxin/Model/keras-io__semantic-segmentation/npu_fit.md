# keras-io__semantic-segmentation · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

原模型使用 TensorFlow HDF5 权重。通过 TensorFlow 导出冻结图，再用 CANN 8.5.0 的 ATC 编译 Ascend910B2C FP32 OM。图像解码和插值沿用 TensorFlow。NPU 通过 ACL 执行 OM，计时记录同步前向。单样本验证未遇到需单独替换的 CUDA 算子。

## 小样本验证

Oxford-IIIT-Pet test 的同一张图已完成 TensorFlow CPU 和 Ascend NPU 推理、导出和评分。TensorFlow CPU 的 mIoU 为 0.611028，Ascend NPU 为 0.610589。NPU 结果见 `result/run_smoke_910b_npu/`，CPU 基线见 `result/run_smoke_910b_cpu/`。

## 全量运行记录

[全量结果](result/run_full_910b.C3Wf4n/results.json) · [运行环境](result/run_full_910b.C3Wf4n/environment.json) · [耗时](result/run_full_910b.C3Wf4n/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
