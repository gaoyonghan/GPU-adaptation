# prithivMLmods--AI-vs-Deepfake-vs-Real NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

- Replaced automatic CUDA/CPU selection with explicit npu:N selection in inference/common.py.
- Kept parquet loading, preprocessing, labels, metrics, and output layout. Replaced CUDA timing and memory calls with NPU equivalents.
- The A100 CUDA torch pin is not installed on 910B. The existing npu-e07 torch/torch-npu pair is used.
- Updated inference/common.py to remove the unreachable CUDA/ONNX fallback check and CUDA/ONNX provider metadata.
- Restricted inference/models.json device capability metadata to npu:N.

## 实际修改的文件

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/prithivMLmods/AI-vs-Deepfake-vs-Real`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/AI-vs-Deepfake-vs-Real`

- 评测资格 `native_registered_scope`，full_local_dataset。

## 验证结果

**冒烟** [run_smoke_004](result/run_smoke_004) · [inference_output.json](result/run_smoke_004/inference_output.json) · [evaluation_summary.json](result/run_smoke_004/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m124](result/run_smoke_004/smoke/m124/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_006](result/run_910b_006) · [inference_output.json](result/run_910b_006/inference_output.json) · [evaluation_summary.json](result/run_910b_006/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m124](result/run_910b_006/full/m124/standardized_classification) | 9,999 | 9,999 | 97.6098% | —（not_applicable_fewer_than_five_classes） | 97.6081% |

### 已记录的固定输入、指标和性能对比

- Full run: result/run_910b_006 on npu:1, 9,999 images.
- evaluate.py completed. Top-1 97.6098%, balanced accuracy 97.6098%.


- Added verified smoke support by truncating the parquet dataset to 10 samples after schema and label-order validation.
- Smoke run: result/run_smoke_004, 10 images on npu:1. Status complete.
- evaluate.py completed for smoke run_smoke_004.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
