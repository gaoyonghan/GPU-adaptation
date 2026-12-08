# Modotte--AIRealNet NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py 和 inference/entrypoint.json，选择单个 npu:x，分开保存冒烟和全量结果。
- 修改 inference/native/run_model.py、inference/native/timing.py 和 inference/native/models.json，使用单 NPU 和同步前向计时，保留样本顺序、类别映射和评测。
- 修改 inference/output_format/classification_inventory.json，将转换阶段的模型和数据引用改为 910B 路径。更新 requirements.txt 和 inference/environment.json，去除 CUDA 专用依赖。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/openfake/images`
  - `/data/lijianxu/classification/gaoyonghan/models/Modotte--AIRealNet/inference/native/indices/181.jsonl`

- 评测资格 `public_replacement`，accepted core/test 5000 real + 5000 fake; seeded cluster sample。

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/Modotte--AIRealNet/result/run_smoke
- 全量 /data/lijianxu/classification/gaoyonghan/models/Modotte--AIRealNet/result/run_910b_001
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m181](result/run_smoke/m181/smoke/m181/standardized_classification) | 10 | 10 | 70.0000% | —（not_applicable_fewer_than_five_classes） | 67.0330% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m181](result/run_910b_001/m181/full/m181/standardized_classification) | 10,000 | 10,000 | 74.7000% | —（not_applicable_fewer_than_five_classes） | 73.9157% |

### 已记录的固定输入、指标和性能对比

- 冒烟 10 张，Top-1 70.0000%，Top-5 不适用。全量 10,000 张，Top-1 74.7000%，Top-5 不适用。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。confidence 的 10 个可比值平均绝对差 2.05e-05，最大 0.000202。true_probability 的 10 个可比值平均绝对差 2.05e-05，最大 0.000202。positive_probability 的 10 个可比值平均绝对差 2.05e-05，最大 0.000202。
  全量。按样本 ID 对齐 A100 归档，10,000 条标签一致，Top-1 预测一致 9,999/10,000（99.9900%）。A100 Top-1 74.6900%，Top-5 不适用。指标变化 Top-1 +0.0100 个百分点。confidence 的 9,999 个可比值平均绝对差 0.000233，最大 0.17。true_probability 的 10,000 个可比值平均绝对差 0.000237，最大 0.17。positive_probability 的 10,000 个可比值平均绝对差 0.000237，最大 0.17。
  910B 前向均值 27.525 ms/图。A100 归档前向均值 52.179 ms/图。两端计时方式及卡上负载可能不同。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
