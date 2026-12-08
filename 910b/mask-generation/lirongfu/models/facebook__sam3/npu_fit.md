# 910B 适配

共享环境 `/data/lijianxu/env/mask-generation/mask-pytorch-npu/`。使用单 NPU 跑 SAM3 Gold 的原 Hydra 验证配置，保留 batch 1、BF16、七个子集和三组标注；mIoU 在 CPU 评分。

## 与 A100 对齐的推理设置

核对了 A100 全量 run `20261125_093832_27899d87` 的七份配置日志和 910B 实际解析的 Hydra 配置。两端单卡、batch size 1、DataLoader workers 4，开启 BF16 autocast，`shuffle`、`pin_memory` 和 `drop_last` 均为 `False`。workers 指每个 DataLoader 的配置值。本轮保留这些设置，910B 的算子替换沿用原来的推理精度策略。两端设备内核与算术实现可有差异。

## 已合入的前向算子

| 前向算子 | 910B 的替换和原因 |
| --- | --- |
| `aten::_addmm_activation.out` | 当前 torch-npu 组合对此融合重载回退到 CPU。保留原 BF16 输入，拆为 NPU 的 `addmm` 和原 GELU/ReLU，避免中间特征往返主机。 |
| `torchvision::roi_align` | 当前 torchvision 入口在 NPU 上回退到 CPU。几何提示编码器改用 `torch_npu.npu_roi_align`，核对 unaligned 坐标、自适应采样和输出 dtype。 |
| `aten::_assert_async` | 当前重载缺少 NPU 内核。Padding 和缓存索引条件在 NPU 计算，主机只读取布尔结果并做同步断言，保留原有输入校验。 |

## 910B 同样本改动前后

MetaCLIP 标注员 a 的两个相同查询，前向耗时从原 CPU 回退版本的 **5,303.55 ms/查询** 降至 **4,678.56 ms/查询**，下降 **11.8%**。这是两查询冷启动测量。mIoU 从 49.784% 变为 50.205%，A100 同查询为 49.975%。候选日志未报告 CPU 算子回退。见 [候选小样本日志](../../../../运行记录/mask-sam3-npu.eIVndv/facebook__sam3.smoke.log)。

## SACo-Gold 全量精度

2026-12-07 已完成七个子集，共 **168,202 个前向查询、504,606 个评分单元**。子集和样本 ID 与 A100 基线完全一致。910B mIoU 为 **85.984%**，A100 为 **85.975%**，差 **+0.009 个百分点**。首轮与续跑日志均未报告 CPU 算子回退。已将通过该验证的三处算子替换接入 910B 正式入口，保留原有 batch、workers 和 BF16 设置。

[全量精度对照](../../../../运行记录/mask-sam3-npu-rerun.IAxPTI/facebook__sam3.full-comparison.json) · [首轮日志](../../../../运行记录/mask-sam3-npu.eIVndv/facebook__sam3.full.log) · [续跑日志](../../../../运行记录/mask-sam3-npu-rerun.IAxPTI/facebook__sam3.full.log)

## 独占前向计时

精度续跑复用了首轮六个已完成子集及其计时，期间曾观察到 SAM3 和 Marigold 同卡。该轮汇总的 **154.38 ms/查询** 含此前的并发计时。A100 全量参考为 **111.87 ms/查询**。独占计时在第一个子集进行到约 53% 时按要求停止，未发布完整延时。后续正式对比应使用独立临时目录从头运行全部七个子集。见 [暂停前日志](../../../../运行记录/mask-sam3-npu-exclusive.IQ83Sd/full-validation.log)。
