# skylord--swin-finetuned-food101 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

- 模型 `skylord--swin-finetuned-food101`，清单第 47 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/food101/data`（validation 3 个 Parquet 分片）。

## 实际修改的文件

- `inference/entrypoint.json` 将支持设备声明为 `npu:N`。`inference/common.py` 校验并绑定单卡，移除闲置的 ONNX 运行记录分支。
- `inference/native/run_model.py` 仅执行指定 NPU 上的前向，使用 NPU 同步、事件计时和显存统计，保留原本的预处理、标签及 CPU 评分逻辑。
- 保留 Food-101 验证分片、101 类映射和预处理。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/skylord/swin-finetuned-food101`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/food101/data/validation-00000-of-00003.parquet`
  - `/data/lijianxu/dataset/food101/data/validation-00001-of-00003.parquet`
  - `/data/lijianxu/dataset/food101/data/validation-00002-of-00003.parquet`

- 评测资格 `native_registered_scope`，test (HF validation name)。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m134](result/run_smoke_010/smoke/m134/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_044](result/run_910b_044) · [inference_output.json](result/run_910b_044/inference_output.json) · [evaluation_summary.json](result/run_910b_044/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m134](result/run_910b_044/full/m134/standardized_classification) | 25,250 | 25,250 | 92.1347% | 98.9188% | 92.1238% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:3`，Top-1 100.00%、Top-5 100.00%。
- 全量 `result/run_910b_044`，25,250 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:3`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_002`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 默认 | Top-1 | 92.135% | 92.135% | 0.000 |
| 默认 | Top-5 | 98.915% | 98.919% | +0.004 |
| 默认 | Macro-F1 | 92.124% | 92.124% | -0.000 |


固定输入取双方全量同序的前 10 个样本。
- 默认分支，`Food-101:test (HF validation name):source-row:0` 至 `Food-101:test (HF validation name):source-row:9`。Top-1 一致 10/10，已导出排序一致 10/10。 原结果只有类别排序，未导出逐类 logits。
- 原生计时记录的模型前向，基线 242.53 图/秒，910B 741.34 图/秒。Batch 分别为 64 和 32。
- 运行记录墙钟分别为 399.13 秒和 239.28 秒，包含实际输入及结果记录开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
