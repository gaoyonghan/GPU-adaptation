# JuanMa360--room-classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

2026-12-06 · `npu-e07` · 四卡容器 `npu:1` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 和 `inference/common.py` 限定单张 `npu:N`，并在各自结果目录运行原生脚本和标准化导出。
- `inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新设备、脚本校验值和依赖。
- `inference/native/run_model.py` 使用 NPU Event、同步与显存统计，沿用 FP32、原处理器和房间模型输出映射到评测的 5 个类别。

- 评测输入为 `/data/lijianxu/dataset/house-rooms/House_Room_Dataset`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/JuanMa360/room-classifier`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/house-rooms`

- 评测资格 `native_registered_scope`，full_local_dataset。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m141](result/run_smoke/smoke/m141/standardized_classification) | 12 | 12 | 100.0000% | —（unavailable_native_output_missing_top5） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m141](result/run_910b_001/full/m141/standardized_classification) | 5,250 | 5,250 | 78.3048% | —（unavailable_native_output_missing_top5） | 78.0622% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。源图 SHA-256 和 Top-1 逐项一致。归档未保存逐类分数。本评测按原生 Top-1 输出评分。
- 独立冒烟 `result/run_smoke` 完成 12 个样本。全量 `result/run_910b_001` 完成 5,250 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 78.2286% → 78.3048%（+0.0762 个百分点）。
- 模型计时 A100 → 910B 为 3.1889 → 0.6430 ms/张，端到端为 16.6293 → 4.5921 ms/张。两端 batch 均为 64，加载线程数以各自原生状态为准。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
