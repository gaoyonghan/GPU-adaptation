# SriramSridhar78--sriram-car-classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

2026-12-06 · `npu-e07` · 四卡容器 `npu:2` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 和 `inference/common.py` 限定单张 `npu:N`，并将运行缓存和日志放在对应结果目录。
- `inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新设备、脚本校验值和依赖。
- `inference/native/run_model.py` 使用 NPU Event、同步与显存统计，移除 CUDA/cuDNN 和 CPU 推理分支，保留 FP32、原预处理和原评测算法。 沿用 Stanford Cars 官方 test 两个 Parquet 分片与 196 类名称映射，保留 Top-1 和 Top-5。

- 评测输入为 `/data/lijianxu/dataset/StanfordCars/data`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/SriramSridhar78/sriram-car-classifier`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/StanfordCars`

- 评测资格 `native_registered_scope`，test。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m153](result/run_smoke_002/smoke/m153/standardized_classification) | 12 | 12 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m153](result/run_910b_001/full/m153/standardized_classification) | 8,041 | 8,041 | 75.4259% | 93.8192% | 75.1117% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。两个 Parquet 分片的 SHA-256 和 12 张的 Top-1、Top-5 排名一致。全量交叉熵为 1.692732 → 1.693544。
- 独立冒烟 `result/run_smoke_002` 完成 12 个样本。全量 `result/run_910b_001` 完成 8,041 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 75.3265% → 75.4259%（+0.0995 个百分点）。Top-5 93.8316% → 93.8192%（-0.0124 个百分点）。
- 模型计时 A100 → 910B 为 3.4362 → 0.6404 ms/张，端到端为 17.6173 → 9.2950 ms/张。两端 batch 均为 64。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
