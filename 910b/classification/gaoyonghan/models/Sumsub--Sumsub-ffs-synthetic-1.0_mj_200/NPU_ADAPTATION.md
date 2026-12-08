# Sumsub--Sumsub-ffs-synthetic-1.0_mj_200 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。 权重校验记录写入对应结果目录。
- `inference/native.py` 将作者模型和预处理输出放到指定 NPU，替换同步计时和显存统计。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/COCO2017/val2017.zip`

- 评测资格 `COCO val2017 real-image-only independent evaluation`。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_200/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_200/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `run_002`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke_002](result/run_smoke_002/score_classification) | 10 | 10 | 80.0000% | —（not_applicable_fewer_than_five_classes） | 88.8889% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/score_classification) | 5,000 | 5,000 | 93.9600% | —（not_applicable_fewer_than_five_classes） | 96.8860% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:2 和 npu-e07。沿用作者 PyTorch 权重、模型和 640×640 预处理。COCO val2017 全部样本标为 by human，准确率表示该类别的召回率。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 80.0000%，A100 80.0000%，差 +0.0000 个百分点。原生分数的 20 个可比值，平均绝对差 0.000818953，最大 0.00186361。
- 全量 5,000 张。Top-1 预测与 A100 一致 4,998/5,000，排序一致 4,998/5,000。Top-1 93.9600%，A100 93.9600%，差 +0.0000 个百分点。原生分数的 9,996 个可比值，平均绝对差 0.000876271，最大 0.0134287。
- 910B 同步前向 134.973 秒，平均 26.995 ms/图。A100 归档前向 199.711 秒，平均 39.942 ms/图。原运行器记录耗时为 910B 183.441 秒、A100 251.712 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
