# timm--vgg19.tv_in1k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

- 模型 `timm--vgg19.tv_in1k`，清单第 59 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/imagenet-1k-parquet/data`（validation 14 个 Parquet 分片）。

## 实际修改的文件

- `inference.py` 接受并转发 `--device npu:x`，Ascend 运行时产物写入当前结果目录。
- `inference/native/run_model.py` 用 `torch.npu.set_device()` 绑定单卡，状态文件记录设备及 batch size。延用原 timm 权重、预处理、Parquet 批处理和逐样本预测。
- 保留 ImageNet-1K Parquet、原 transform 与 FP32 路径。首次启动在已有 `run.log` 的目录触发入口保护，改用新目录 `run_910b_045` 完成全量。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00000-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00001-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00002-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00003-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00004-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00005-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00006-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00007-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00008-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00009-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00010-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00011-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00012-of-00014.parquet`
  - `/data/lijianxu/dataset/imagenet-1k-parquet/data/validation-00013-of-00014.parquet`

- 评测资格 `official_validation_set`，validation。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke_010](result/run_smoke_010/standardized_classification) | 10 | 10 | 60.0000% | 100.0000% | 60.0000% |

**全量** [run_910b_045](result/run_910b_045) · [inference_output.json](result/run_910b_045/inference_output.json) · [evaluation_summary.json](result/run_910b_045/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_045](result/run_910b_045/standardized_classification) | 50,000 | 50,000 | 72.3920% | 90.8760% | 71.9776% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:0`，Top-1 60.00%、Top-5 100.00%。
- 全量 `result/run_910b_045`，50,000 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:0`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_20261129`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 默认 | Top-1 | 72.392% | 72.392% | 0.000 |
| 默认 | Top-5 | 90.884% | 90.876% | -0.008 |
| 默认 | Macro-F1 | 71.977% | 71.978% | +0.000 |


固定输入取双方全量同序的前 10 个样本。
- 默认分支，`val-000000` 至 `val-000009`。Top-1 一致 10/10，已导出排序一致 10/10。同一类别的已保存 概率最大绝对差 0.000749。
- 包含读取、预处理和预测落盘的原生循环，基线 435.13 图/秒，910B 374.38 图/秒。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
