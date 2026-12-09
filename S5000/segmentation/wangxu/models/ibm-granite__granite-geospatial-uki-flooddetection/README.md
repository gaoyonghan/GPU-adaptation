# ibm-granite__granite-geospatial-uki-flooddetection

基于 A100 归档实现的 S5000 图像分割项目。

## A100 基线

源项目说明位于 `shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/ibm-granite__granite-geospatial-uki-flooddetection/README.md`。复跑采用 A100 正式运行记录中的模型权重和实验配置。

## 数据集

- [`UKI-Flood`](../../../../dataset/UKI-Flood/) 评测划分为 `holdout`。

使用数据集目录中的 `evaluation_samples.jsonl` 保留评测划分和样本顺序。

## 运行与结果

模型权重、运行和结果见下文。

<!-- a100-segmentation-weights-synced -->
## A100 权重同步

该项目的 A100 权重归档已完整同步，共 4 个文件。相对路径按源归档保留。文件 SHA-256 见 `weights/model_files.sha256`。

<!-- wangxu-s5000-segmentation-start -->
## S5000 推理和评分

按 [环境说明](../../environment/README.md) 激活 wangxu_segmentation_geo，从平台根目录执行。

~~~bash
python -B segmentation/wangxu/models/ibm-granite__granite-geospatial-uki-flooddetection/inference.py
python -B segmentation/evaluate.py --run-dir segmentation/wangxu/models/ibm-granite__granite-geospatial-uki-flooddetection/result/run_001
~~~

默认全量评测主划分，写入 result/run_001/ 并调用公共评分。重跑时用 --result-dir 指定新运行目录，--limit 用于小样本检查，--dataset 用于选择配置中的其他数据集。

A100 的主评测集为 UKI-Flood，覆盖 9 个评分单元。源模型位于 shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/ibm-granite__granite-geospatial-uki-flooddetection，推理入口 SHA-256 为 f045dbe243510bae35a8a7db17e1407168479dcca377c0fa5e1da545647d648e。权重校验见 weights/model_files.sha256。

运行归档包含标准 COCO 分割包、预测缓存、评分、前向计时、环境记录、运行日志和源码快照。评分指标的适用范围见 results.json。平台依赖版本以各次运行的环境记录为准。



2026-12-03 14:59:28（北京时间）完成正式评测。输入 9 个源样本，公共评分覆盖 9 个评分单元。

| 指标 | S5000 |
|---|---:|
| IoU | 64.6568% |
| Mask AP@[.50:.95] | 29.4719% |
| AP50 | 66.9417% |
| AP75 | 22.2772% |
| 平均前向耗时 | 31.6705 ms/源样本 |

精度 fp32，batch 1，预热 1 次，CPU 线程 4，seed 42。
<!-- wangxu-s5000-segmentation-end -->
