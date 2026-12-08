# therealcyberlord--stanford-car-vit-patch16 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

- 模型 `therealcyberlord--stanford-car-vit-patch16`，清单第 49 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/stanford_cars`。

## 实际修改的文件

- `inference/native/run_model.py` 接受单个 `npu:x` 和现有精度参数。
- `inference/native/engine.py` 校验 NPU 设备，使用 NPU autocast、同步与显存统计。计时使用 `perf_counter`，包含张量搬运、同步前向和 Top-k 处理。旧结果的计时标签仍为 `CUDA events`，对应数值按实际 NPU 计时区间解释。
- 保留 Stanford Cars 测试 Parquet、分类头权重以及 Top-5 logits 导出。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/stanford_cars`

- 评测资格 `public_replacement`，dataset/stanford_cars · tanganke/stanford_cars test (8041 images)。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke_010](result/run_smoke_010/standardized_classification) | 10 | 10 | 70.0000% | 100.0000% | 66.6667% |

**全量** [run_910b_044](result/run_910b_044) · [inference_output.json](result/run_910b_044/inference_output.json) · [evaluation_summary.json](result/run_910b_044/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_044](result/run_910b_044/standardized_classification) | 8,041 | 8,041 | 85.8848% | 97.4133% | 85.7912% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:1`，Top-1 70.00%、Top-5 100.00%。
- 全量 `result/run_910b_044`，8,041 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:2`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_001`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 默认 | Top-1 | 85.885% | 85.885% | 0.000 |
| 默认 | Top-5 | 97.401% | 97.413% | +0.012 |
| 默认 | Macro-F1 | 85.789% | 85.791% | +0.003 |


固定输入取双方全量同序的前 10 个样本。
- 默认分支，`test-00000-of-00002:0` 至 `test-00000-of-00002:9`。Top-1 一致 10/10，已导出排序一致 10/10。同一类别的已保存 logits 最大绝对差 0.0625。
- 记录的前向段，基线按 CUDA 事件，910B 按含搬运、同步和 Top-k 的墙钟，基线 2403.00 图/秒，910B 2037.61 图/秒。Batch 分别为 64 和 32。
- 运行记录墙钟分别为 28.05 秒和 79.89 秒，包含实际输入及结果记录开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
