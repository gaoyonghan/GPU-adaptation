# ZhengPeng7__BiRefNet_HR-matting

基于 A100 归档实现的 S5000 图像分割项目。

## A100 基线

源项目说明位于 `shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/ZhengPeng7__BiRefNet_HR-matting/README.md`。复跑采用 A100 正式运行记录中的模型权重和实验配置。

## 数据集

- [`P3M-10k`](../../../../dataset/P3M-10k/) 评测划分为 `P3M-500-NP`。

使用数据集目录中的 `evaluation_samples.jsonl` 保留评测划分和样本顺序。

## 运行与结果

模型权重、运行和结果见下文。

<!-- a100-segmentation-weights-synced -->
## A100 权重同步

该项目的 A100 权重归档已完整同步，共 4 个文件。相对路径按源归档保留。文件 SHA-256 见 `weights/model_files.sha256`。

<!-- wangxu-s5000-segmentation-start -->
## S5000 推理和评分

按 [环境说明](../../environment/README.md) 激活 wangxu_segmentation，从平台根目录执行。

~~~bash
model_dir='segmentation/wangxu/models/ZhengPeng7__BiRefNet_HR-matting'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --stage full --force --result-dir "$run_dir"
~~~

命令全量评测 P3M-500-NP，将预测和评分保存到新运行目录。入口在全量阶段调用公共评分，已有结果可从平台根目录用 `python -B segmentation/evaluate.py --run-dir "$run_dir"` 复核。`--limit` 用于小样本检查。

A100 的主评测集为 P3M-10k，覆盖 500 个评分单元。源模型位于 shenligong/model inference for GPU adaptation/segmentation/qiuchuangxin/Model/ZhengPeng7__BiRefNet_HR-matting，推理入口 SHA-256 为 ac1e5f9fcafbdbe379604d5cdc3ff35bd3de5abbb0b407678589d1513c242db7。权重校验见 weights/model_files.sha256。

运行归档包含标准 COCO 分割包、预测缓存、评分、前向计时、环境记录、运行日志和源码快照。评分指标的适用范围见 results.json。平台依赖版本以各次运行的环境记录为准。



### 首次运行记录

2026-12-03 15:27:10（北京时间）完成运行，见 [run_001](result/run_001/)。该轮在 MUSA 的 BatchNorm 前向出现 NaN，量化后全部成为空前景。输入 500 个源样本，公共评分覆盖 500 个评分单元。

| 指标 | S5000 |
|---|---:|
| IoU | 0.0000% |
| Mask AP@[.50:.95] | 0.0000% |
| AP50 | 0.0000% |
| AP75 | 0.0000% |
| 平均前向耗时 | 773.6029 ms/源样本 |

精度 fp32，batch 1，预热 1 次，CPU 线程 4，seed 42。
### S5000 修正后全量复跑

北京时间 2026-12-03 18:51:54 完成。使用同一份检查点、P3M-500-NP 全部 500 张和原样本顺序。FP32、batch 1、预热 1 次、CPU 线程 4、seed 42。修正层按推理公式处理检查点中存储的正无穷运行方差，并在掩膜量化前检查模型输出的有限性。

| 指标 | A100 | S5000 |
|---|---:|---:|
| IoU | 99.2591% | 99.2592% |
| Mask AP@[.50:.95] | 99.8945% | 99.8945% |
| AP50 | 100.0000% | 100.0000% |
| AP75 | 100.0000% | 100.0000% |
| 平均前向耗时（ms/源样本） | 757.9648 | 802.9838 |

评分和验收见 [result/run_002/](result/run_002/)。

<!-- wangxu-s5000-segmentation-end -->
