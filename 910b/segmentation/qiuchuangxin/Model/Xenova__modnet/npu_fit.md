# Xenova__modnet · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

保留 ONNX 预处理尺寸规则，按尺寸编译 OM。前向使用同步 ACL 执行，计时不含输入输出拷贝。PPM-100 单样本推理、导出及评分通过，记录位于 `result/run_smoke_910b.gG4aCw/`。

PPM-100 清单涉及 14 种预处理尺寸，均已生成 OM。另用两个不同尺寸样本验证了同进程切换 OM、导出和评分，记录位于 `result/run_shape_check.W6NzOZ/`。

## 全量运行记录

[全量结果](result/run_full_910b.HzeOYF/results.json) · [运行环境](result/run_full_910b.HzeOYF/environment.json) · [耗时](result/run_full_910b.HzeOYF/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
