# ZhengPeng7__BiRefNet_lite · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

NPU 上的可变形卷积调用 `torch_npu.npu_deformable_conv2d`，将 torchvision 交错排列的 `dy/dx` 转为昇腾算子使用的 `dx、dy、mask`，沿用模型的卷积参数。

前向计时只包围模型调用，并在起止处同步 NPU。预处理、输出转掩码、导出及 CPU 评分在计时范围外。

## 小样本验证

2026-12-05 在 `seg-pytorch-npu` 环境使用 `npu:0`、FP32、batch 1 和一次预热，跑通 DIS5K `DIS-VD` 的 2 张图（`DIS-VD:1#Accessories#1#Bag#3811492306_4ae60c73b6_o`、`DIS-VD:1#Accessories#1#Bag#6815402415_e01c1a41e6_o`）。评分见 [results.json](result/run_smoke_910b_fit.mj5oC4/results.json)，前向时间见 [timing.json](result/run_smoke_910b_fit.mj5oC4/timing.json)。

## 全量运行记录

[全量结果](result/run_full_910b.Px55WK/results.json) · [运行环境](result/run_full_910b.Px55WK/environment.json) · [耗时](result/run_full_910b.Px55WK/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
