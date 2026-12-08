# 910B 适配

共享环境 `/data/lijianxu/env/mask-generation/mask-pytorch-npu/`。权重包使用字符串路径进行 mmap，兼容本环境的 torch-npu 加载器。

保留 Transformers SAM 的权重、预处理和点提示批次，模型及输入使用 NPU。FP32 前向计时同步 NPU，覆盖图像编码与提示掩码解码。

## 小样本验证

2026-12-06 在 `npu:0` 跑通COCO-2017 的 LVIS v1 val，2 个实例点提示的推理、导出及评分，mIoU 为 0.453034。本轮运行日志未报告 NPU 算子回退或不支持错误。

评分见 [metrics.json](result/npu_smoke.VlGeJe/metrics.json)，算子日志见 [run.log](result/npu_smoke.VlGeJe/run.log)，计时见 [inference_time.json](result/runs/00c660c270af46e68157616815ffe34c/inference_time.json)。
