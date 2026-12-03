# Organika/sdxl-detector

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/Organika_sdxl-detector'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

CIFAKE 完整 test 划分 20,000 张，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Accuracy（Top-1）、artificial 的 Precision 和 Recall，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_223319_838791`](result/full_a100_20261127_223319_838791/)
- 评测范围：20,000 张图片。
- [运行摘要](result/full_a100_20261127_223319_838791/summary.json) · [评分结果](result/full_a100_20261127_223319_838791/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重与数据集

采用 [Hugging Face 权重](https://huggingface.co/Organika/sdxl-detector)，修订为 `b37fede8562cb72b89ec201c0987f96ba21b518a`。
`weights/` 保存官方权重、预处理配置和 SHA-256 清单。
复用仓库根目录下的 `dataset/CIFAKE/test-00000-of-00001.parquet`，覆盖 20,000 张。
标签映射为 `CIFAKE FAKE -> artificial (0), REAL -> human (1)`。

## S5000 历史记录 · 运行

按S5000 端的环境说明激活 `wangxu_musa`，在仓库根目录执行。

```bash
model='classification/wangxu/models/Organika_sdxl-detector'
run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

S5000 使用 FP32、eager、batch size 32、4 workers、CPU 线程 1/1、1 批预热。
关闭 AMP 和 TF32。计时以输入传输完成后、前向开始前同步 MUSA 为起点，前向结束后同步为终点。

## 结果

每次运行保存 `summary.json`、逐图预测、日志和标准分类评分包。
Accuracy（Top-1）取公共评分的 `metrics.top1_accuracy`，Precision 和 Recall 取 `per_class` 中
类别 `artificial`（ID 0）的值，平均前向耗时取推理摘要。Top-5 标记为不适用。

## 已知限制

- CIFAKE is a cross-dataset benchmark with 32x32 images and Stable Diffusion 1.4 fakes.

<!-- four-binary-checklist-start -->
## S5000 历史记录 · 新增模型验收与正式结果

### 权重与数据

[模型固定版本](https://huggingface.co/Organika/sdxl-detector/tree/b37fede8562cb72b89ec201c0987f96ba21b518a)：`b37fede8562cb72b89ec201c0987f96ba21b518a`。
权重和官方配置在 `weights/`，文件为 `config.json`, `preprocessor_config.json`, `model.safetensors`；
固定版本和校验值见 `weights/model_files.sha256`，运行前核对 SHA-256。
共享输入为 `dataset/CIFAKE/test-00000-of-00001.parquet`，数据 SHA-256 为 `7767d5285d009471175ac7985c60367d82a34088f29c67185da7af2c53b7975d`。
CIFAKE test 全部 20,000 张，FAKE 和 REAL 各 10,000 张，原图 32×32；结果为该数据集上的跨数据集评测。
类别映射：`CIFAKE FAKE -> artificial (0), REAL -> human (1)`。

### 环境与运行

按S5000 端的环境说明创建并激活 `wangxu_musa`，使用共享 `wangxu_musa.yml`。
从仓库根目录执行默认完整推理：

    python -B classification/wangxu/models/Organika_sdxl-detector/inference.py

默认 `musa:0`；卡忙时通过 `--device` 指定空闲卡，结果保存到本模型 `result/<run-id>/`。
数据读取、必要的准备、官方预处理、标签映射和标准结果转换均在 inference.py 及其 inference/ 实现中完成。
不依赖个人绝对路径或软链接；模型输入尺寸按官方配置，本项目为 224×224。
推理后直接用公共单标签入口评分：

    python -B classification/evaluate.py --run-dir <本模型结果目录>

预期输出：summary.json、samples.csv、predictions.csv、run.log、源码快照、worker_threads/、
inference_output.json 与 standardized_classification/ 的 annotations.json、predictions.json、protocol.json、metrics.json。
无需模型专属评分入口，公共 evaluate.py 保持原样。

### 正式结果与限制

配置：FP32、eager、batch 32、4 workers、CPU 线程 1/1、1 批预热、关闭 AMP/TF32。
计时每批前后同步 MUSA，排除预热、解码、预处理、传输与后处理，包含最后不足 32 张的批次。
完整覆盖 20,000 张、625 个正式计时批次。
Precision/Recall 正类为 `artificial`，不以宏平均字段代替。二分类 Top-5 标为不适用。
正式结果：`result/full_s5000_20261126_234228_908221/`（S5000 原运行路径）。
完成时间 `2026-11-26T23:43:47.575539+08:00`，实际设备 `MTT S5000 (musa:0)`。

| Accuracy（Top-1） | Precision（artificial） | Recall（artificial） | 平均前向（ms/张） |
|---:|---:|---:|---:|
| 57.4100% | 68.2782% | 27.6800% | 2.6397 |

训练与评测图片的重叠情况尚未独立核实；本结果代表上述数据与标签定义，不作为未经核验的独立泛化结论。
<!-- four-binary-checklist-end -->
