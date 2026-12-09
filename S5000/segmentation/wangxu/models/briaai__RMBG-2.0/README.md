# briaai__RMBG-2.0

基于 A100 归档实现的 S5000 图像分割项目。

## A100 基线

源项目说明位于 `shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0/README.md`。复跑采用 A100 正式运行记录中的模型权重和实验配置。

## 数据集

- [`DIS5K`](../../../../dataset/DIS5K/) 评测划分为 `DIS-TE1`、`DIS-TE2`、`DIS-TE3`、`DIS-TE4`。

使用数据集目录中的 `evaluation_samples.jsonl` 保留评测划分和样本顺序。

## 运行与结果

模型权重、运行和结果见下文。

<!-- a100-segmentation-weights-synced -->
## A100 权重同步

该项目的 A100 权重归档已完整同步，共 6 个文件。相对路径按源归档保留。文件 SHA-256 见 `weights/model_files.sha256`。

<!-- wangxu-s5000-segmentation-start -->
## S5000 推理和评分

按 [环境说明](../../environment/README.md) 激活 wangxu_segmentation，从平台根目录执行。

~~~bash
python -B segmentation/wangxu/models/briaai__RMBG-2.0/inference.py
python -B segmentation/evaluate.py --run-dir segmentation/wangxu/models/briaai__RMBG-2.0/result/run_001
~~~

默认全量评测主划分，写入 result/run_001/ 并调用公共评分。重跑时用 --result-dir 指定新运行目录，--limit 用于小样本检查，--dataset 用于选择配置中的其他数据集。

A100 的主评测集为 DIS5K，覆盖 2,000 个评分单元。源模型位于 shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0，推理入口 SHA-256 为 2ff8aac1ae151396e5a433901270ac5ab361db2a94a476f46b0e2386f3c5127e。权重校验见 weights/model_files.sha256。

运行归档包含标准 COCO 分割包、预测缓存、评分、前向计时、环境记录、运行日志和源码快照。评分指标的适用范围见 results.json。平台依赖版本以各次运行的环境记录为准。



首轮全量结果目录已清理。该轮基线分数和耗时记录在[复跑对比报告](result/perf_s5000_20261203_190318_835091814/performance_comparison.json)中。

精度 fp32，batch 1，预热 1 次，CPU 线程 4，seed 42。
<!-- wangxu-s5000-segmentation-end -->

## 性能口径复测

已完成全量复跑。公共评分覆盖 2,000 个评测单元。IoU 94.9343%，Mask AP 86.1660%，平均前向耗时 147.5274 ms/张。查看[复跑对比报告](result/perf_s5000_20261203_190318_835091814/performance_comparison.json)。

显式启用 MUSA 矩阵乘 TF32，复核 A100 的 high 精度设置。先核对复测评分，再采用新耗时。

从平台根目录执行以下命令。结果写入新的性能复测目录。

~~~bash
model='segmentation/wangxu/models/briaai__RMBG-2.0'
run="$model/result/perf_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --performance-comparison --result-dir "$run"
~~~
