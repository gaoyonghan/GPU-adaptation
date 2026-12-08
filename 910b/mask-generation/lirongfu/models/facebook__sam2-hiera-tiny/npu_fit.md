# 910B 适配

共享环境 `/data/lijianxu/env/mask-generation/mask-pytorch-npu/`。权重包使用字符串路径进行 mmap，兼容本环境的 torch-npu 加载器。

原生 SAM2 视频构建器使用 NPU 并沿用 BF16 autocast、原视频初始化和传播策略。将复数 RoPE 改为等价的实数乘加，原来的去小孔 CUDA 扩展在此评测协议中已关闭。同步 NPU 的前向计时沿用图像编码与跟踪步边界。原公式与实数公式已在空键、单段键及重复记忆键上对照。

## 小样本验证

2026-12-06 在 `npu:0` 跑通DAVIS-2017 的首段完整验证视频，共 69 帧的推理、导出及评分，mIoU 为 0.849661。本轮运行日志未报告 NPU 算子回退或不支持错误。

评分见 [metrics.json](result/npu_smoke.lQfC1B/metrics.json)，算子日志见 [run.log](result/npu_smoke.lQfC1B/run.log)，计时见 [inference_time.json](result/runs/0a412f0db2504096b35aa4c400a8052a/inference_time.json)。
