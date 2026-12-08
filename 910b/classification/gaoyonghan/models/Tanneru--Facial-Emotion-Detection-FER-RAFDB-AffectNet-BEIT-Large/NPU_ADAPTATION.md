# Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_m81_fer2013.py` 在指定 NPU 上运行 BEiT，记录同步前向计时和显存。
- `inference/native/run_m81_fer2013.sh` 复用 npu-e07，并为两阶段分别调用统一评测。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/fer2013/deadskull7/fer2013.csv`

- 评测资格 `provisional_label_mapping`，PrivateTest，public_replacement，accepted_for_report=false，仅保留临时指标。

- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_repair_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_20261205_150837_966277](result/run_smoke/m081/smoke/run_20261205_150837_966277/standardized_classification) | 10 | 10 | 30.0000% | —（unavailable_native_output_missing_top5） | 22.2222% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_20261205_150929_351829](result/run_910b_001/m081/full/run_20261205_150929_351829/standardized_classification) | 3,589 | 3,589 | 65.5336% | —（unavailable_native_output_missing_top5） | 58.8960% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:1 和 npu-e07。FER2013 PrivateTest 全量覆盖。作者标签配置仅给出 LABEL_0…LABEL_6，继续使用 A100 的候选映射，指标为临时结果。按样本核对像素 SHA-256 一致。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 30.0000%，A100 30.0000%，差 +0.0000 个百分点。logits的 70 个可比值，平均绝对差 0.0126565，最大 0.050344。
- 全量 3,589 张。Top-1 预测与 A100 一致 3,578/3,589，排序一致 3,578/3,589。Top-1 65.5336%，A100 65.5893%，差 -0.0557 个百分点。logits的 25,123 个可比值，平均绝对差 0.0115769，最大 0.0800481。
- 910B 同步前向 18.637 秒，平均 5.193 ms/图。A100 归档缺少独立前向计时。

## 限制与待办

评测计算已完成。`accepted_for_report=false` 的分支仅保留临时结果。
