# nateraw/food

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/nateraw_food'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

Food-101 完整 validation 划分 25,250 张，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Top-1 和 Top-5，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_223437_774145`](result/full_a100_20261127_223437_774145/)
- 评测范围：25,250 张图片。
- [运行摘要](result/full_a100_20261127_223437_774145/summary.json) · [评分结果](result/full_a100_20261127_223437_774145/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

来源为 https://huggingface.co/nateraw/food 。
权重和官方配置存于 weights/，校验清单为 model_files.sha256。

## 数据集

Food-101 validation 全部 25,250 张，源文件位于 dataset/Food-101/。

按类别名称映射标签，包含 cheesecake 与 cheese_plate 的编号转换。


## 预期输出

result/<run-id>/ 保存逐样本预测、样本清单、类别映射、日志、摘要、源码快照及标准评分包。
正式报告 Top-1、Top-5、平均前向耗时。

## 已知限制

正式运行结果见下方验收记录。
原权重训练数据与评测图片的重叠情况尚未独立核实。

<!-- five-model-checklist-start -->
## S5000 历史记录 · 新增模型验收与正式结果

### 权重

[模型固定版本](https://huggingface.co/nateraw/food/tree/8991abd49ea01ebf502aeda51d4f12a59c603e01)：`8991abd49ea01ebf502aeda51d4f12a59c603e01`。
文件保存在 `weights/`：`config.json`, `preprocessor_config.json`, `pytorch_model.bin`。
`weights/model_files.sha256` 记录版本和文件校验值，运行前核对固定版本的 SHA-256。

### 数据集与准备

Food-101 validation，全量 25,250 张，dataset/Food-101/。读取、必要的准备、官方预处理、类别/标签映射及标准结果转换均由统一 inference.py 或其 inference/ 内模型专用实现完成。
从仓库根目录和共享 dataset/ 读取输入，不依赖个人绝对路径或软链接。

### 环境与运行命令

按S5000 端的环境说明创建并激活 `wangxu_musa`（依赖为 `wangxu_musa.yml`），从仓库根目录运行：

    python -B classification/wangxu/models/nateraw_food/inference.py

默认完整划分、musa:0，使用 `--device` 指定可用卡，`--output-dir` 指定本模型 result/ 内新目录。
运行需有足够空闲显存；默认卡忙时显式选择空闲 S5000，不通过降低 batch 或精度改变评测口径。

完成推理后用公共入口评分：

    python -B classification/evaluate.py --run-dir <本模型结果目录>

### 预期输出与实际结果

输出到 `result/<run-id>/`，保留 summary.json、运行状态、计时和 samples.csv、predictions.csv、源码快照、worker_threads/、inference_output.json、standardized_classification/ 和公共 metrics.json。
配置为 FP32、eager、batch 32、4 个加载进程、CPU 线程 1/1、预热 1 批、关闭 AMP/TF32。
前向计时每批前后同步 MUSA，排除预热、读取、预处理、传输、后处理，包含最后一批。
正式结果：`result/full_s5000_20261126_143040_173553480/`（S5000 原运行路径），完成时间 `2026-11-26T14:31:59.868806+08:00`。
实际设备 `MTT S5000 (musa:0)`，核验覆盖 25,250 张及 790 个计时批次。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 89.1446% | 97.7030% | 2.0611 |

### 已知限制

成绩对应所列数据划分，模型训练数据与本轮评测数据的重叠尚未独立核实。 源类别与模型类别按名称映射，包含 cheesecake 与 cheese_plate 的编号差异。

<!-- five-model-checklist-end -->
