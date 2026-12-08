# PriyamSheta--EmotionClassModel NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

2026-12-06 · `npu-e07` · 四卡容器 `npu:0` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 和 `inference/common.py` 限定单张 `npu:N`，并将运行缓存和日志放在对应结果目录。
- `inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新设备、脚本校验值和依赖。
- `inference/native/run_model.py` 使用 NPU Event、同步与显存统计，移除 CUDA/cuDNN 和 CPU 推理分支，保留 FP32、原预处理和原评测算法。 沿用 FER2013 privateTest 中的 Happy/Sad 子集，从 3,589 张中按原规则计入 1,473 张。冒烟只加载筛选后的前 12 张。

- 评测输入为 `/data/lijianxu/dataset/fer2013/data/privateTest-00000-of-00001-4b8a0715cf1b7560.parquet`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/PriyamSheta/EmotionClassModel`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/fer2013/data/privateTest-00000-of-00001-4b8a0715cf1b7560.parquet`

- 评测资格 `native_registered_scope`。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m139](result/run_smoke_002/smoke/m139/standardized_classification) | 12 | 12 | 83.3333% | —（not_applicable_fewer_than_five_classes） | 83.3333% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m139](result/run_910b_001/full/m139/standardized_classification) | 1,473 | 1,473 | 84.1141% | —（not_applicable_fewer_than_five_classes） | 83.7345% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。Parquet 文件 SHA-256 和 12 张 Top-1 一致，两端均判对 10 张。全量交叉熵为 0.402563 → 0.402863。
- 独立冒烟 `result/run_smoke_002` 完成 12 个样本。全量 `result/run_910b_001` 完成 1,473 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 84.1141% → 84.1141%（+0.0000 个百分点）。
- 模型计时 A100 → 910B 为 3.7326 → 0.6435 ms/张，端到端为 5.8669 → 2.7412 ms/张。两端 batch 均为 64。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
