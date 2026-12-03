# cafeai/cafe_aesthetic

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/cafeai_cafe_aesthetic'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

AADB 完整 TestNew 划分 1,000 张，标注分数大于等于 0.5 为 aesthetic，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Accuracy（Top-1）、aesthetic 的 Precision 和 Recall，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_223616_700185`](result/full_a100_20261127_223616_700185/)
- 评测范围：1,000 张图片。
- [运行摘要](result/full_a100_20261127_223616_700185/summary.json) · [评分结果](result/full_a100_20261127_223616_700185/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重与数据集

采用 [Hugging Face 权重](https://huggingface.co/cafeai/cafe_aesthetic)，修订为 `48a343764f786abc1ca8aaddfcd60a688a70da9b`。
`weights/` 保存官方权重、预处理配置和 SHA-256 清单。
复用仓库根目录下的 `dataset/AADB/AADBinfo.mat`，覆盖 1,000 张。
标签映射为 `AADB score >= 0.5 -> aesthetic (1), score < 0.5 -> not_aesthetic (0)`。

## S5000 历史记录 · 运行

按S5000 端的环境说明激活 `wangxu_musa`，在仓库根目录执行。

```bash
model='classification/wangxu/models/cafeai_cafe_aesthetic'
run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

S5000 使用 FP32、eager、batch size 32、4 workers、CPU 线程 1/1、1 批预热。
关闭 AMP 和 TF32。计时以输入传输完成后、前向开始前同步 MUSA 为起点，前向结束后同步为终点。

## 结果

每次运行保存 `summary.json`、逐图预测、日志和标准分类评分包。
Accuracy（Top-1）取公共评分的 `metrics.top1_accuracy`，Precision 和 Recall 取 `per_class` 中
类别 `aesthetic`（ID 1）的值，平均前向耗时取推理摘要。Top-5 标记为不适用。

## 已知限制

- Binarized photographic aesthetics on the full official TestNew split.
- AADB scores measure photographic aesthetics under the dataset's raters.

<!-- four-binary-checklist-start -->
## S5000 历史记录 · 新增模型验收与正式结果

### 权重与数据

[模型固定版本](https://huggingface.co/cafeai/cafe_aesthetic/tree/48a343764f786abc1ca8aaddfcd60a688a70da9b)：`48a343764f786abc1ca8aaddfcd60a688a70da9b`。
权重和官方配置在 `weights/`，文件为 `config.json`, `preprocessor_config.json`, `pytorch_model.bin`；
固定版本和校验值见 `weights/model_files.sha256`，运行前核对 SHA-256。
共享输入为 `dataset/AADB/AADBinfo.mat`，数据 SHA-256 为 `307e6b84666f3901ac7c56d3fc058859634517cc8f11acc0db8865ab22d4b567`。
AADB TestNew 全部 1,000 张；官方 testNameList/testScore 按文件名配对。人工平均分 >=0.5 映射为 aesthetic (1)，其余为 not_aesthetic (0)，不根据测试成绩调阈值。test_manifest.json 记录原图 SHA-256，inference/aadb_data.py 负责原始标注校验和数据读取。结果属于摄影审美数据上的跨数据集二分类评测，不等同于作者的 Waifu Diffusion 数据筛选标准。
类别映射：`AADB score >= 0.5 -> aesthetic (1), score < 0.5 -> not_aesthetic (0)`。

### 环境与运行

按S5000 端的环境说明创建并激活 `wangxu_musa`，使用共享 `wangxu_musa.yml`。
从仓库根目录执行默认完整推理：

    python -B classification/wangxu/models/cafeai_cafe_aesthetic/inference.py

默认 `musa:0`；卡忙时通过 `--device` 指定空闲卡，结果保存到本模型 `result/<run-id>/`。
数据读取、必要的准备、官方预处理、标签映射和标准结果转换均在 inference.py 及其 inference/ 实现中完成。
不依赖个人绝对路径或软链接；模型输入尺寸按官方配置，本项目为 384×384。
推理后直接用公共单标签入口评分：

    python -B classification/evaluate.py --run-dir <本模型结果目录>

预期输出：summary.json、samples.csv、predictions.csv、run.log、源码快照、worker_threads/、
inference_output.json 与 standardized_classification/ 的 annotations.json、predictions.json、protocol.json、metrics.json。
无需模型专属评分入口，公共 evaluate.py 保持原样。

### 正式结果与限制

配置：FP32、eager、batch 32、4 workers、CPU 线程 1/1、1 批预热、关闭 AMP/TF32。
计时每批前后同步 MUSA，排除预热、解码、预处理、传输与后处理，包含最后不足 32 张的批次。
完整覆盖 1,000 张、32 个正式计时批次。
Precision/Recall 正类为 `aesthetic`，不以宏平均字段代替。二分类 Top-5 标为不适用。
正式结果：`result/full_s5000_20261126_234349_117849/`（S5000 原运行路径）。
完成时间 `2026-11-26T23:44:19.175950+08:00`，实际设备 `MTT S5000 (musa:0)`。

| Accuracy（Top-1） | Precision（aesthetic） | Recall（aesthetic） | 平均前向（ms/张） |
|---:|---:|---:|---:|
| 57.6000% | 58.6507% | 92.4528% | 7.1527 |

训练与评测图片的重叠情况尚未独立核实；本结果代表上述数据与标签定义，不作为未经核验的独立泛化结论。
<!-- four-binary-checklist-end -->
