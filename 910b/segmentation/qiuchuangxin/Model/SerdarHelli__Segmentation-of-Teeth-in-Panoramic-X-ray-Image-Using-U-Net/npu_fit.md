# SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

从原始 TensorFlow SavedModel 冻结 serving_default，使用 ATC 编译 Ascend910B2C FP32 OM。输入为 1×512×512×1。保留原始图像预处理、阈值和评分口径。前向使用同步 ACL 执行，输入和输出拷贝在计时之外。

Teeth author_fixed_holdout 单样本推理与评分完成，前向 3.07 ms，结果见 `result/run_smoke_910b_npu/`。

## 全量运行记录

[全量结果](result/run_full_910b.g2vkJk/results.json) · [运行环境](result/run_full_910b.g2vkJk/environment.json) · [耗时](result/run_full_910b.g2vkJk/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
