# dima806/fairface_age_image_detection

<!-- a100-face-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/dima806_fairface_age_image_detection'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

FairFace validation 共 10,954 张，使用 `dataset/FairFace/val.pt`，按 S5000 正式运行顺序处理完整划分。输入与标签由模型入口校验。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Top-1 和 Top-5，`summary.json` 记录平均前向耗时。
<!-- a100-face-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_214944_726457`](result/full_a100_20261127_214944_726457/)
- 评测范围：10,954 张图片。
- [运行摘要](result/full_a100_20261127_214944_726457/summary.json) · [评分结果](result/full_a100_20261127_214944_726457/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

[Hugging Face 模型](https://huggingface.co/dima806/fairface_age_image_detection) 固定修订 `4e02ab8057ea7fd74b1670940995c5dfda3e6ec0`。
本地文件为 `config.json`, `preprocessor_config.json`, `model.safetensors`，校验记录见 `weights/model_files.sha256`。

## 数据集

FairFace 官方验证集，共 10,954 张、9 个年龄段。训练和评测样本的重叠情况待核实。

## S5000 历史记录 · 运行

按S5000 端的环境说明激活 `wangxu_musa`，从仓库根目录运行。

```bash
model='classification/wangxu/models/dima806_fairface_age_image_detection'
run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -B classification/evaluate.py --run-dir "$run"
```

## S5000 历史记录 · 输出

`standardized_classification/`、`summary.json`。公共评分生成 Top-1、Top-5，平均前向耗时取自推理摘要。

MTT S5000，FP32，eager，batch 32，4 workers，CPU 线程 1/1，1 批预热。
关闭 AMP 和 TF32。平均前向耗时为同步后的累计前向毫秒数除以实际图片数。

<!-- five-model-checklist-start -->
## S5000 历史记录 · 新增模型验收与正式结果

### 权重

[模型固定版本](https://huggingface.co/dima806/fairface_age_image_detection/tree/4e02ab8057ea7fd74b1670940995c5dfda3e6ec0)：`4e02ab8057ea7fd74b1670940995c5dfda3e6ec0`。
文件保存在 `weights/`：`config.json`, `preprocessor_config.json`, `model.safetensors`。
`weights/model_files.sha256` 记录版本和文件校验值，运行前核对固定版本的 SHA-256。

### 数据集与准备

FairFace validation，全量 10,954 张，dataset/FairFace/val.pt。读取、必要的准备、官方预处理、类别/标签映射及标准结果转换均由统一 inference.py 或其 inference/ 内模型专用实现完成。
从仓库根目录和共享 dataset/ 读取输入，不依赖个人绝对路径或软链接。

### 环境与运行命令

按S5000 端的环境说明创建并激活 `wangxu_musa`（依赖为 `wangxu_musa.yml`），从仓库根目录运行：

    python -B classification/wangxu/models/dima806_fairface_age_image_detection/inference.py

默认完整划分、musa:0，使用 `--device` 指定可用卡，`--output-dir` 指定本模型 result/ 内新目录。
运行需有足够空闲显存；默认卡忙时显式选择空闲 S5000，不通过降低 batch 或精度改变评测口径。

完成推理后用公共入口评分：

    python -B classification/evaluate.py --run-dir <本模型结果目录>

### 预期输出与实际结果

输出到 `result/<run-id>/`，保留 summary.json、运行状态、计时和 samples.csv、predictions.csv、源码快照、worker_threads/、inference_output.json、standardized_classification/ 和公共 metrics.json。
配置为 FP32、eager、batch 32、4 个加载进程、CPU 线程 1/1、预热 1 批、关闭 AMP/TF32。
前向计时每批前后同步 MUSA，排除预热、读取、预处理、传输、后处理，包含最后一批。
正式结果：`result/full_s5000_20261126_200700_820951/`（S5000 原运行路径），完成时间 `2026-11-26T20:07:47.744772+08:00`。
实际设备 `MTT S5000 (musa:0)`，核验覆盖 10,954 张及 343 个计时批次。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 59.1382% | 99.7170% | 2.0558 |

### 已知限制

成绩对应所列数据划分，模型训练数据与本轮评测数据的重叠尚未独立核实。 年龄段按名称映射，Top-5 仅表示真实年龄段进入五个最高分选项。

<!-- five-model-checklist-end -->
