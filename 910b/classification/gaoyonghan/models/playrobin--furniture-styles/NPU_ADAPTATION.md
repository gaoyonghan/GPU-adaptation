# playrobin--furniture-styles NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

- Changed the entrypoint and native runner from cuda:0 to npu:0.
- Kept parquet/ImageFolder loading, label alignment, predictions, and metrics. Disabled CUDA autocast and use FP32 on NPU.
- Replaced CUDA synchronization, cache, and memory calls with NPU calls.
- Updated inference/native/prepare_dataset.py to resolve the diffusion preparation device from MODEL_DEVICE with npu:0 as the default.
- Updated inference/native/engine.py timing comment to describe NPU asynchronous execution.

## 实际修改的文件

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/interior_3cls`

- 评测资格 `public_replacement`，dataset/interior_3cls · tonijhanel/my_interior_design_dataset test 中 3 个可对应类 (1047 images)。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/standardized_classification) | 10 | 10 | 30.0000% | —（not_applicable_fewer_than_five_classes） | 15.3846% |

**全量** [run_910b_008](result/run_910b_008) · [inference_output.json](result/run_910b_008/inference_output.json) · [evaluation_summary.json](result/run_910b_008/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_008](result/run_910b_008/standardized_classification) | 1,047 | 1,047 | 36.7717% | —（not_applicable_fewer_than_five_classes） | 17.9236% |

### 已记录的固定输入、指标和性能对比

- Full run: result/run_910b_008 on single-container logical npu:0, 1,047 images.
- evaluate.py completed. Top-1 36.7717%.
- The dataset covers 3 of the model 5 classes, so this result has a label-space mismatch limitation.
- The result is retained for traceability and is not directly comparable to a complete five-class test.


- Smoke run: result/run_smoke, 10 images on npu:3. Status complete.
- evaluate.py completed for smoke run_smoke.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
