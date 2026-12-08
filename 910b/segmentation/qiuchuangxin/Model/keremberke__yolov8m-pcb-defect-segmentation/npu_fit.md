# keremberke__yolov8m-pcb-defect-segmentation · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

使用 Ultralytics 8.4.132。当前 910B 环境直接调用 `torchvision::nms` 会回退到 CPU。为在 NPU 上执行 NMS，本模型在 NPU 后处理阶段调用 `torch_npu.npu_nms_v4`。纯前向耗时仍取 Ultralytics 的 `result.speed['inference']`，NMS 在该计时结束后执行。导出和评分在 CPU 执行。

## 小样本验证

2026-12-05 使用 `seg-yolo-npu` 环境，在 `npu:0` 上以 FP32、batch 1、预热 1 次运行 PCB-Defect `valid` 的 2 张图（`valid:0`、`valid:1`）。推理、导出和评分通过。记录见 [results.json](result/run_smoke_910b_nms.ZACx79/results.json) 和 [timing.json](result/run_smoke_910b_nms.ZACx79/timing.json)。

## 全量运行记录

[全量结果](result/run_full_910b.aRoM4y/results.json) · [运行环境](result/run_full_910b.aRoM4y/environment.json) · [耗时](result/run_full_910b.aRoM4y/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
