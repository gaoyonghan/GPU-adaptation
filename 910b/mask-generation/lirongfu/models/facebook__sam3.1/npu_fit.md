# 910B 适配

共享环境 `/data/lijianxu/env/mask-generation/mask-pytorch-npu/`。权重包使用字符串路径进行 mmap，兼容本环境的 torch-npu 加载器。

模型、视频帧、点提示及跟踪缓存使用 NPU，沿用 BF16 autocast。关闭 FA3 并使用原生 PyTorch 注意力路径。将非重叠布尔掩码的 clamp 改为等价的逻辑与，解决 aclnnClamp 对 DT_BOOL 报错。保留原来的视频编码等计时钩子并同步 NPU。现有钩子未覆盖全部 multiplex 跟踪内部运算，耗时仅反映已计时部分。

## 前向算子

| 前向算子 | 910B 的替换和原因 |
| --- | --- |
| `aten::_addmm_activation.out` | 当前 torch-npu 组合对此融合重载回退到 CPU。保留原 BF16 输入，拆为 NPU 的 `addmm` 和原 GELU/ReLU，避免中间特征往返主机。 |
| `torchvision::roi_align` | 当前 torchvision 入口在 NPU 上回退到 CPU。几何提示编码器改用 `torch_npu.npu_roi_align`，核对 unaligned 坐标、自适应采样和输出 dtype。 |
| `aten::_assert_async` | 当前重载缺少 NPU 内核。Padding 和缓存索引条件在 NPU 计算，主机只读取布尔结果并做同步断言，保留原有输入校验。 |

## 910B 同样本改动前后

用 DAVIS `bike-packing` 的同一段 69 帧视频复测。原 CPU 回退版本 **1,248.71 ms/帧**，替换后 **186.95 ms/帧**，下降 **85.0%**。两次沿用同一组前向钩子，评测包中的 134 个计分单元身份一致。见 [替换后的同样本日志](../../../../运行记录/mask-sam3-npu.eIVndv/facebook__sam3.1.smoke.log)。

## DAVIS-2017 全量验证

2026-12-06 在 `npu:0` 完成 30 段视频、1,999 个计时帧、3,862 个评分单元。与 A100 的评分单元 ID 和分组摘要一致。910B mIoU 为 **72.888%**，A100 为 **73.018%**，差 **−0.129 个百分点**。全量日志未报告 CPU 算子回退。

原有前向钩子记录 910B **96.817 ms/帧** 与 A100 **70.634 ms/帧**。该口径覆盖既有钩子所测模块，multiplex 跟踪的部分内部运算未包含。

已将通过本次验证的算子源码和映射同步到正式推理入口。验收证据见 [全量对照 JSON](../../../../运行记录/mask-sam3-npu.eIVndv/facebook__sam3.1.full-comparison.json) 和 [910B 全量日志](../../../../运行记录/mask-sam3-npu.eIVndv/facebook__sam3.1.full.log)。
