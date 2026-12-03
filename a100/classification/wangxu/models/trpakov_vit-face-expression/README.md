# trpakov/vit-face-expression

<!-- a100-face-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/trpakov_vit-face-expression'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

FER2013 PrivateTest 共 3,589 张，使用 `dataset/FER2013/fer2013.csv`，按 S5000 正式运行顺序处理完整划分。输入与标签由模型入口校验。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，公共评分输出
Top-1 和 Top-5，`summary.json` 记录平均前向耗时。
<!-- a100-face-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_215204_153228`](result/full_a100_20261127_215204_153228/)
- 评测范围：3,589 张图片。
- [运行摘要](result/full_a100_20261127_215204_153228/summary.json) · [评分结果](result/full_a100_20261127_215204_153228/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

来源为 https://huggingface.co/trpakov/vit-face-expression 。
权重及官方配置保存在 weights/，校验清单为 model_files.sha256。

## 数据集

使用仓库 dataset/FER2013/fer2013.csv 中的完整 PrivateTest 划分，共 3,589 张。
推理入口按类别名称将 FER2013 原始标签映射到模型的七类输出。


## 预期输出

结果保存在 result/<run-id>/，包含逐图预测、样本清单、日志、摘要、源码快照和标准评分包。
报告 Accuracy、宏平均 Precision、宏平均 Recall、平均前向耗时。

## 已知限制

模型输出面部表情类别。结果对应 FER2013 PrivateTest，
原权重训练数据与该划分的重叠情况尚未独立核实。

<!-- trpakov-checklist-start -->
## S5000 历史记录 · 运行与评测

模型为 [`trpakov/vit-face-expression`](https://huggingface.co/trpakov/vit-face-expression/tree/ef0bc6fc34241b6587e7e009e7711357be28c024)，固定版本 `ef0bc6fc34241b6587e7e009e7711357be28c024`。
权重在 `weights/`：`config.json`、`preprocessor_config.json`、`model.safetensors`；
`model_files.sha256` 记录下载校验值。可从国内镜像的该固定版本下载以上三个文件。

共享数据为仓库根目录 `dataset/FER2013/fer2013.csv`，使用 PrivateTest 全部 3,589 张。
FER2013 原始灰度图为 48×48；入口转为 RGB，再按官方配置处理为 224×224。
数据来源为 `DerrickUnleashed/FER-2013` 的原始 FER2013 CSV。
原始标签按名称映射为模型顺序：`angry, disgust, fear, happy, neutral, sad, surprise`。

按S5000 端的环境说明创建并激活 `wangxu_musa`，从仓库根目录执行默认完整推理：

    python -B classification/wangxu/models/trpakov_vit-face-expression/inference.py

如需明确指定结果目录，并用公共入口评分：

    model='classification/wangxu/models/trpakov_vit-face-expression'
    run="$model/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
    python -B "$model/inference.py" --output-dir "$run" &&
    python -B classification/evaluate.py --run-dir "$run"

默认 `musa:0`，可用 `--device` 指定卡号。`inference.py` 包含数据校验、图像读取、标签映射、
官方预处理、完整推理及标准结果转换。输出在 `result/<run-id>/`，包括 `summary.json`、
`samples.csv`、`predictions.csv`、源码快照、运行日志、线程证据、`inference_output.json`
及 `standardized_classification/`。公共评分生成 `evaluation_summary.json` 和 `metrics.json`。

配置为 FP32、eager、batch size 32、4 个加载进程、CPU 两类线程各 1、预热 1 批、关闭 AMP/TF32。
计时在每批前向前后同步 MUSA，排除预热、读取、预处理、传输和后处理，包含最后不足 32 张的批次。
3,589 张图片全部评分，113 个正式计时批次。

正式结果：`result/full_s5000_20261126_131507_665508672/`（S5000 原运行路径）。完成时间 `2026-11-26T13:15:39.353448+08:00`；
实际设备 `MTT S5000 (musa:0)`。

| Top-1 | Top-5 | 平均前向（ms/张） |
|---:|---:|---:|
| 71.8027% | 98.7740% | 2.0566 |

限制：结果仅代表 FER2013 PrivateTest，训练样本与该划分的重叠情况尚未独立核实，不能据此认定为独立泛化性能。
低分辨率表情标签不等同于对人物真实心理状态的判断。七分类的 Top-5 较宽松，需同时查看 Top-1。
本模型无需专属评分入口，也不改变公共 `classification/evaluate.py` 或仓库目录结构。
<!-- trpakov-checklist-end -->
