# skyau--dog-breed-classifier-vit NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

- 模型 `skyau--dog-breed-classifier-vit`，清单第 46 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/stanford-dogs`。

## 实际修改的文件

- `inference/entrypoint.json` 将支持设备声明为 `npu:N`。`inference/common.py` 校验并绑定单卡，移除闲置的 ONNX 运行记录分支。
- `inference/native/run_model.py` 仅执行指定 NPU 上的前向，使用 NPU 同步、事件计时和显存统计，保留原本的预处理、标签及 CPU 评分逻辑。
- 保留 Stanford Dogs 测试集、120 类对齐和图像预处理。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/skyau/dog-breed-classifier-vit`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/stanford-dogs`

- 评测资格 `native_registered_scope`，test。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m107](result/run_smoke_010/smoke/m107/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_044](result/run_910b_044) · [inference_output.json](result/run_910b_044/inference_output.json) · [evaluation_summary.json](result/run_910b_044/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m107](result/run_910b_044/full/m107/standardized_classification) | 8,580 | 8,580 | 90.8508% | 99.2075% | 90.1722% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:2`，Top-1 100.00%、Top-5 100.00%。
- 全量 `result/run_910b_044`，8,580 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:2`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_002`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 默认 | Top-1 | 90.886% | 90.851% | -0.035 |
| 默认 | Top-5 | 99.207% | 99.207% | 0.000 |
| 默认 | Macro-F1 | 90.208% | 90.172% | -0.035 |


固定输入取双方全量同序的前 10 个样本。
- 默认分支，`Stanford Dogs:test:source-row:0` 至 `Stanford Dogs:test:source-row:9`。Top-1 一致 10/10，已导出排序一致 9/10。 原结果只有类别排序，未导出逐类 logits。
- 原生计时记录的模型前向，基线 324.42 图/秒，910B 1495.23 图/秒。Batch 分别为 128 和 32。
- 运行记录墙钟分别为 112.31 秒和 77.04 秒，包含实际输入及结果记录开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
