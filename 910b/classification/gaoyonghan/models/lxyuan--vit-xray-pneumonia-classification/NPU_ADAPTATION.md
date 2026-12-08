# lxyuan--vit-xray-pneumonia-classification NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native.py` 使用指定 NPU 运行原 Transformers Pipeline，记录同步前向和原生端到端耗时，保留 ZIP、标签、softmax 与预测格式。
- `inference.py` 将权重校验记录保存到全量结果目录。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/chest-xray-classification/data/test.zip`

- 评测资格 `full_local_split`，keremberke/chest-xray-classification，test。

- 评测数据 `/data/lijianxu/dataset/chest-xray-classification/data/test.zip`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/lxyuan--vit-xray-pneumonia-classification/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/lxyuan--vit-xray-pneumonia-classification/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `run_003`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/score_classification) | 10 | 10 | 90.0000% | —（not_applicable_fewer_than_five_classes） | 89.8990% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/score_classification) | 582 | 582 | 96.7354% | —（not_applicable_fewer_than_five_classes） | 96.1374% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:2`，环境 `npu-e07`。沿用 ZIP 的 test 划分 582 张，保持父目录标签和原 Pipeline。冒烟从两类各选 5 张。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 90.0000%，A100 90.0000%，差 +0.0000 个百分点。按类别对齐的概率中 20 个可比值的平均绝对差 2.72185e-05，最大 0.000116888。
- 全量 582 张。Top-1 预测一致 582/582。910B Top-1 96.7354%，A100 96.7354%，差 +0.0000 个百分点。按类别对齐的概率中 1,164 个可比值的平均绝对差 0.000134059，最大 0.00383919。
- 910B 同步前向 5.320 秒（9.141 ms/图）。A100 归档缺少独立前向计时。
- 原生计时记录的整段耗时为 910B 9.111 秒，A100 7.740 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
