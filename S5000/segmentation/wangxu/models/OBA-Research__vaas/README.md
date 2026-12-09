# OBA-Research__vaas

基于 A100 归档实现的 S5000 图像分割项目。

## A100 基线

源项目说明位于 `shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/OBA-Research__vaas/README.md`。复跑采用 A100 正式运行记录中的模型权重和实验配置。

## 数据集

- [`CASIA2`](../../../../dataset/CASIA2/) 评测划分为 `full_public_evaluation_corpus`。
- [`DF2023`](../../../../dataset/DF2023/) 评测划分为 `seed42_train_holdout_10000`。

使用数据集目录中的 `evaluation_samples.jsonl` 保留评测划分和样本顺序。

## 运行与结果

模型权重、运行和结果见下文。

<!-- a100-segmentation-weights-synced -->
## A100 权重同步

该项目的 A100 权重归档已完整同步，共 10 个文件。相对路径按源归档保留。文件 SHA-256 见 `weights/model_files.sha256`。

<!-- wangxu-s5000-segmentation-start -->
## S5000 推理和评分

按 [环境说明](../../environment/README.md) 激活 wangxu_segmentation，从平台根目录执行。

~~~bash
python -B segmentation/wangxu/models/OBA-Research__vaas/inference.py
python -B segmentation/evaluate.py --run-dir segmentation/wangxu/models/OBA-Research__vaas/result/run_001
~~~

默认全量评测主划分，写入 result/run_001/ 并调用公共评分。重跑时用 --result-dir 指定新运行目录，--limit 用于小样本检查，--dataset 用于选择配置中的其他数据集。

A100 的主评测集为 CASIA2，覆盖 12,614 个评分单元。源模型位于 shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/OBA-Research__vaas，推理入口 SHA-256 为 18b3438bb55ff397631b512e97971db6f70b28dd4fc82245eef32ae2f85f356f。权重校验见 weights/model_files.sha256。

运行归档包含标准 COCO 分割包、预测缓存、评分、前向计时、环境记录、运行日志和源码快照。评分指标的适用范围见 results.json。平台依赖版本以各次运行的环境记录为准。

本次以 A100 归档中已有正式评分的主数据集为复跑范围。其余配置的数据集可通过参数单独运行。

2026-12-03 13:55:23（北京时间）完成正式评测。输入 12,614 个源样本，公共评分覆盖 12,614 个评分单元。

| 指标 | S5000 |
|---|---:|
| IoU | 7.2179% |
| Mask AP@[.50:.95] | 1.0839% |
| AP50 | 2.3984% |
| AP75 | 0.9826% |
| 平均前向耗时 | 17.1487 ms/源样本 |

精度 fp32，batch 1，预热 1 次，CPU 线程 4，seed 42。
<!-- wangxu-s5000-segmentation-end -->
