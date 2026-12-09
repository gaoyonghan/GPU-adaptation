# bwittmann__vesselFM

基于 A100 归档实现的 S5000 图像分割项目。

## A100 基线

源项目说明位于 `shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/bwittmann__vesselFM/README.md`。复跑采用 A100 正式运行记录中的模型权重和实验配置。

## 数据集

- [`OCTA`](../../../../dataset/OCTA/) 评测划分为 `public_manual_test`。

使用数据集目录中的 `evaluation_samples.jsonl` 保留评测划分和样本顺序。

## 运行与结果

模型权重、运行和结果见下文。

<!-- a100-segmentation-weights-synced -->
## A100 权重同步

该项目的 A100 权重归档已完整同步，共 3 个文件。相对路径按源归档保留。文件 SHA-256 见 `weights/model_files.sha256`。

<!-- wangxu-s5000-segmentation-start -->
## S5000 推理和评分

按 [环境说明](../../environment/README.md) 激活 wangxu_segmentation，从平台根目录执行。

~~~bash
python -B segmentation/wangxu/models/bwittmann__vesselFM/inference.py
python -B segmentation/evaluate.py --run-dir segmentation/wangxu/models/bwittmann__vesselFM/result/run_001
~~~

默认全量评测主划分，写入 result/run_001/ 并调用公共评分。重跑时用 --result-dir 指定新运行目录，--limit 用于小样本检查，--dataset 用于选择配置中的其他数据集。

A100 的主评测集为 OCTA，覆盖 960 个评分单元。源模型位于 shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/bwittmann__vesselFM，推理入口 SHA-256 为 5e7c77336a0e6bccd9f563977dd96979da35b9eece60dda67c45dc16f79fec91。权重校验见 weights/model_files.sha256。

运行归档包含标准 COCO 分割包、预测缓存、评分、前向计时、环境记录、运行日志和源码快照。评分指标的适用范围见 results.json。平台依赖版本以各次运行的环境记录为准。



首轮全量结果目录已清理。该轮基线分数和耗时记录在[复跑对比报告](result/perf_s5000_retry_tf32_20261203_191527_702341177/performance_comparison.json)中。

精度 fp32，batch 1，预热 1 次，CPU 线程 4，seed 42。
<!-- wangxu-s5000-segmentation-end -->

## 性能口径复测

已完成全量复跑。公共评分覆盖 960 个评测单元。IoU 29.4808%，Mask AP 0.0726%，平均前向耗时 306.1849 ms/体。查看[复跑对比报告](result/perf_s5000_retry_tf32_20261203_191527_702341177/performance_comparison.json)。

启用 muDNN 卷积 TF32，按 6 个体数据及 960 个切片评分。此前诊断观察到掩码变化，A100 历史归档未记录实际卷积 TF32 开关。该实验单独报告速度和评分。

从平台根目录执行以下命令。结果写入新的性能复测目录。

~~~bash
model='segmentation/wangxu/models/bwittmann__vesselFM'
run="$model/result/perf_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --performance-comparison --result-dir "$run"
~~~
