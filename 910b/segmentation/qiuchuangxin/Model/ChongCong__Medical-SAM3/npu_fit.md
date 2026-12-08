# ChongCong__Medical-SAM3 · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

`inference.py` 的实际主入口选用 `npu:0`，注册 `torch_npu` 并检查设备可用性。设备同步和执行环境记录改为 NPU。沿用模型权重、数据协议和本地 CPU 评分入口。

## 算子和模型改动

将图像模型与处理器迁到同一 NPU，采用局部 NPU BF16 autocast，权重从本地 2D checkpoint 加载。解码器的相对位置坐标改为随模型移动的非持久化缓冲区，消除构造时的硬编码 CUDA。Triton EDT 延迟导入，非 CUDA 交互点采样使用上游 CPU 距离变换分支。该次文本冒烟未覆盖该交互分支以及视频路径。现有构建配置关闭 FA3 并走 PyTorch 注意力路径。实测 torchvision::roi_align 和 aten::_assert_async 由后端回退 CPU，首个是视觉算子，后者是断言。

## 小样本验证

使用原始数据样本和固定划分清单，执行设备为 `npu:0`，精度设置为 `bf16`。一张 CVC-ClinicDB test 图像，使用文本提示 Polyp。CHASE_DB1 为可选的补充协议。

已完成推理、评测包导出和离线评分。结果位于 `result/run_smoke_910b_03/results.json`，该目录同时保存环境、耗时和运行日志。当前验证范围为一个源样本。

## 全量运行记录

[全量结果](result/run_full_910b.g1IpC2/results.json) · [运行环境](result/run_full_910b.g1IpC2/environment.json) · [耗时](result/run_full_910b.g1IpC2/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
