# prithivMLmods--Alphabet-Sign-Language-Detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

- Replaced automatic CUDA/CPU selection with explicit npu:N selection in inference/common.py.
- Kept A-Z selection, excluded classes, preprocessing, metrics, and output layout. Replaced CUDA timing and memory calls with NPU equivalents.
- The A100 CUDA torch pin is not installed on 910B. The existing npu-e07 torch/torch-npu pair is used.
- Updated inference/common.py to remove CUDA visibility and ONNX-provider recording fields from NPU execution records.
- Restricted inference/models.json device capability metadata to npu:N.

## 实际修改的文件

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/prithivMLmods/Alphabet-Sign-Language-Detection`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/asl-alphabet-test`

- 评测资格 `native_registered_scope`，test。

## 验证结果

**冒烟** [run_smoke_004](result/run_smoke_004) · [inference_output.json](result/run_smoke_004/inference_output.json) · [evaluation_summary.json](result/run_smoke_004/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m125](result/run_smoke_004/smoke/m125/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 88.8889% |

**全量** [run_910b_005](result/run_910b_005) · [inference_output.json](result/run_910b_005/inference_output.json) · [evaluation_summary.json](result/run_910b_005/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m125](result/run_910b_005/full/m125/standardized_classification) | 780 | 780 | 67.6923% | 92.4359% | 65.5576% |

### 已记录的固定输入、指标和性能对比

- Full run: result/run_910b_005 on npu:2, 780 A-Z images.
- evaluate.py completed. Top-1 67.6923%, Top-5 92.4359%, balanced accuracy 67.6923%.


- Added verified smoke support by truncating the A-Z sample list to 10 images after class validation.
- Smoke run: result/run_smoke_004, 10 images on npu:2. Status complete.
- evaluate.py completed for smoke run_smoke_004.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
