# shi-labs__oneformer_ade20k_swin_large · 910B 适配记录

[使用说明](README.md) · [模型索引](../../README.md)

模型前向使用 NPU，导出及评分在 CPU 运行。OneFormer 从模型目录读取 ADE20K 类别元数据和 tokenizer，离线加载。

## 小样本验证

使用 FP32、单样本批次和一次预热。样本 `validation:ADE_val_00000001` 的推理、导出和评分均已完成。运行记录在 `result/run_smoke_910b.1pPwUA/`。

## 全量运行记录

[全量结果](result/run_full_910b.IqyKSV/results.json) · [运行环境](result/run_full_910b.IqyKSV/environment.json) · [耗时](result/run_full_910b.IqyKSV/timing.json)

该记录标记为 `status=complete`、`scope=full`。数据划分、样本数、指标及计时单位以该次运行文件为准。历史记录用于追溯已有验证，新容器仍需环境自检和实际运行。
