# 910B 适配

复用 `mask-pytorch-npu`，保留 A100 原 BF16、视频传播与评分协议。载入模型和文本 token 时使用指定 NPU，BF16 autocast 改用 NPU。视频记忆 RoPE 用实数乘加表示复数旋转，PyTorch SDPA 由 NPU 选择设备内核。语言和图像编码沿用 eager 路径。A100 历史日志同样显示 FlashAttention 未安装。

原 910B 权重尾段缺失。复用 171 个已核对的前缀块，仅从 A100 补齐剩余 56 个块，再逐块校验并打开 ZIP 中央目录。损坏原包保存在试验目录。

## 小样本与 A100 对照

SeCVOS 首段视频 `-klPo9pilc4` 共 135 帧，368 个评分单元与 A100 完全一致。mIoU 为 910B **82.974%**、A100 **82.958%**，相差 **+0.0165 个百分点**。日志未报告 CPU 前向算子回退。运行时提示 eager 路径未实现滑动窗口注意力，同视频精度已核对，该提示的影响范围尚未跨视频验证。此次只跑一段视频。见 [对照结果](../../../../运行记录/mask-remaining-npu.2nbgIA/sec-same-video.json) 和 [验证日志](../../../../运行记录/mask-remaining-npu.2nbgIA/sec-repaired-test.log)。
