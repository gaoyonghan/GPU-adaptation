# 910B 适配

环境使用 `mask-pytorch-npu`。视频入口的 BF16 autocast 由 CUDA 切换至 NPU，仍采用逐视频传播、首帧掩码提示和原有前向计时钩子。注意力继续调用 PyTorch SDPA，由 NPU 选择设备内核。RoPE 用实数乘加表示原复数旋转，保留不参与旋转的 token 及重复帧位置。位置频率注册为非持久 buffer，随模型搬运。CUDA 专用 SDPA 上下文已从 NPU 适配源码清除。

用原复数公式在 CPU 对照 FP32 和 BF16，覆盖空输入、重复位置和不旋转 token。DAVIS-2017 `bike-packing` 的 69 帧在 910B 完成前向，134 个评分单元的 mIoU 为 **87.828%**，日志未报告 CPU 算子回退。这里只验证单视频和已覆盖的旋转分支，未做 DAVIS 全量。见 [验证日志](../../../../运行记录/mask-npu-next.ufc79C/edgetam.log)。
