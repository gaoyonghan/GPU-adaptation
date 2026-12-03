# Camais03/camie-tagger-v2

<!-- a100-mixed-runtime:start -->
## A100 运行

使用[统一 CUDA 环境](../../environment/README.md)，从仓库根目录执行。
权重和配置位于 `weights/`，官方版本及 SHA-256 见 `weights/model_files.sha256`。

```bash
model='classification/wangxu/models/Camais03_camie-tagger-v2'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run"
```

Danbooru2022 固定分片 `data/data-0001.zip` 的 5,000 对图像和标签，保持 S5000 的样本顺序与标签映射。
FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。
CUDA 同步计时范围为单批模型前向。结果保存在 `result/`，模型内评分输出 mAP、Micro-F1 和 Macro-F1，`summary.json` 记录平均前向耗时。
<!-- a100-mixed-runtime:end -->

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261127_222832_955138`](result/full_a100_20261127_222832_955138/)
- 评测范围：5,000 张图片。
- [运行摘要](result/full_a100_20261127_222832_955138/summary.json) · [评分结果](result/full_a100_20261127_222832_955138/standardized_multilabel/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重

来源：https://huggingface.co/Camais03/camie-tagger-v2 。固定版本及每个文件的 SHA-256 见 `weights/model_files.sha256`。
原权重、官方元数据和模型源码保存在 `weights/`，运行时逐项校验，检查点采用 `strict=True` 加载。
V2 固定版本源码末尾包含残缺的未使用 `def predict`，加载适配仅在内存中移除这一行，使用完整 forward。

## 数据集

复用仓库共享的 `dataset/danbooru2022/data/data-0001.zip`，无需重新下载或解压图片。
来源：`animelover/danbooru2022`，版本 `1b0f7054c795b945a77ce0246d43c9597f602c59`。
ZIP SHA-256：`8655665a5adc7fc28b982be075c4e42269b66f50bc5f55b7b33ada4a8924e098`。
范围为该固定分片全部 5,000 组图片和标签，与 JoyTag 的样本 ID 和顺序一致。
这属于 Danbooru2022 固定分片评测，不代表 Camie 作者的 20,116 张验证划分。

源标签按逗号拆分，以下划线转空格后的文本与本模型 70,527 个标签逐项匹配。
不根据缺失元数据额外生成年份或内容分级标签。未匹配标签排除并记录；没有匹配标签的图片仍保留。
源标签缺失视为对应模型标签的负类，Danbooru 标注可能不完整。

## S5000 历史记录 · 环境与运行

使用S5000 端的环境说明的 `wangxu_musa.yml`，激活 `wangxu_musa` 后，从仓库根目录执行：

    python -B classification/wangxu/models/Camais03_camie-tagger-v2/inference.py

默认 `musa:0`，使用 `--device` 指定其他卡。默认运行完整 5,000 张并直接生成多标签结果和评分。
固定 FP32、eager、batch size 32、4 workers、CPU 线程 1/1、1 批预热、关闭 AMP/TF32。
Camie 自身的 512×512 预处理保持不变，不套用 JoyTag 的 448×448 预处理。
模型专用多标签评分沿用已选方案，公共单标签 `classification/evaluate.py` 保持不变。

## S5000 历史记录 · 输出和指标

每次独立写入 `result/<run-id>/`，包含 `summary.json`、`samples.json`、`tag_mapping_report.json`、
`source/` 源码快照及 `standardized_multilabel/annotations.json`、`logits.npy`、`metrics.json`。
Micro-F1 覆盖模型全部标签；mAP 和 Macro-F1 仅对本分片有正样本的标签取平均。
两个模型的 F1 阈值均固定为概率 `>= 0.5`，不在这份评测数据上调整。
最终报告 mAP、Micro-F1、Macro-F1（百分比，四位小数）和平均前向耗时（ms/张，四位小数）。
前向计时每批前后同步 MUSA，排除预热、读图、预处理、传输及后处理，包含最后一批；共 157 个正式批次。

## 已知限制

这是固定 5,000 张分片上的评测；训练数据重叠未独立核实，不作为作者验证集复现成绩。
由于各模型词表和阈值不同，即使与 JoyTag 共用图片，也不能直接把其分数视为同口径优劣比较。
数据切换后的正式运行结果见下方验收记录。

<!-- camie-v2-stats-fix -->
V2 的 model_stats 为只读属性；通过内部 _flags 字典关闭附加统计，不改变权重、预测计算和既定推理配置。

<!-- five-model-checklist-start -->
## S5000 历史记录 · 新增模型验收与正式结果

### 权重

[模型固定版本](https://huggingface.co/Camais03/camie-tagger-v2/tree/7d40c1b85b86ab4f607b2caf26b1b50c99db743e)：`7d40c1b85b86ab4f607b2caf26b1b50c99db743e`。
文件保存在 `weights/`：`camie-tagger-v2.safetensors`, `camie-tagger-v2-metadata.json`, `model_loader.py`。
`weights/model_files.sha256` 记录版本和文件校验值，运行前核对固定版本的 SHA-256。

### 数据集与准备

Danbooru2022 固定 ZIP 分片全部 5,000 张，dataset/danbooru2022/data/data-0001.zip。读取、必要的准备、官方预处理、类别/标签映射及标准结果转换均由统一 inference.py 或其 inference/ 内模型专用实现完成。
从仓库根目录和共享 dataset/ 读取输入，不依赖个人绝对路径或软链接。

### 环境与运行命令

按S5000 端的环境说明创建并激活 `wangxu_musa`（依赖为 `wangxu_musa.yml`），从仓库根目录运行：

    python -B classification/wangxu/models/Camais03_camie-tagger-v2/inference.py

默认完整划分、musa:0，使用 `--device` 指定可用卡，`--output-dir` 指定本模型 result/ 内新目录。
运行需有足够空闲显存；默认卡忙时显式选择空闲 S5000，不通过降低 batch 或精度改变评测口径。

入口直接生成 standardized_multilabel/ 并完成模型内多标签评分；这是用户明确批准的 Camie 例外，不宣称公共单标签评分器支持该格式。

### 预期输出与实际结果

输出到 `result/<run-id>/`，保留 summary.json、运行状态、计时和 samples.json、tag_mapping_report.json、source/、standardized_multilabel/annotations.json、logits.npy、metrics.json。
配置为 FP32、eager、batch 32、4 个加载进程、CPU 线程 1/1、预热 1 批、关闭 AMP/TF32。
前向计时每批前后同步 MUSA，排除预热、读取、预处理、传输、后处理，包含最后一批。
正式结果：`result/full_s5000_20261126_204703_508478/`（S5000 原运行路径），完成时间 `2026-11-26T20:48:53.661797+08:00`。
实际设备 `MTT S5000 (musa:6)`，核验覆盖 5,000 张及 157 个计时批次。

| mAP | Micro-F1 | Macro-F1 | 平均前向（ms/张） |
|---:|---:|---:|---:|
| 47.0570% | 50.1588% | 33.7857% | 12.9706 |

### 已知限制

mAP、Macro-F1 仅对该分片有正样本的标签平均；Micro-F1 使用全部 70,527 标签。F1 阈值固定为概率 >=0.5；词表外标签排除并计数，缺失标注按负类处理，不生成缺失年份/分级标注。结果不代表作者 20,116 张验证划分，训练数据重叠尚未核实；不能与不同词表、阈值的 JoyTag 分数直接比较。

<!-- five-model-checklist-end -->
