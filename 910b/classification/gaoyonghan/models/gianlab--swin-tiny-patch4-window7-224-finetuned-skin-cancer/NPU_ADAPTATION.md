# gianlab--swin-tiny-patch4-window7-224-finetuned-skin-cancer NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

Model: gianlab--swin-tiny-patch4-window7-224-finetuned-skin-cancer.

## 实际修改的文件

Files used by the NPU path: inference/native/run_model.py and inference/models.json.
inference/native/run_model.py completed the full inference phase on npu:3.
inference/models.json declares NPU-only device capability: yes.
The existing preprocessing, label mapping, prediction format, and standardized classification output were retained.
The run used the npu-e07 Python environment and the existing CANN 8.5.0 and torch-npu runtime without the A100 CUDA environment.

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/gianlab/swin-tiny-patch4-window7-224-finetuned-skin-cancer`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/HAM10000`

- 评测资格 `native_registered_scope`。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m135](result/run_smoke_002/smoke/m135/standardized_classification) | 12 | 12 | 83.3333% | 100.0000% | 57.7381% |

**全量** [run_910b_001_002](result/run_910b_001_002) · [inference_output.json](result/run_910b_001_002/inference_output.json) · [evaluation_summary.json](result/run_910b_001_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m135](result/run_910b_001_002/full/m135/standardized_classification) | 2,003 | 2,003 | 72.1917% | 98.1028% | 24.5831% |

### 已记录的固定输入、指标和性能对比

Result directory: /data/lijianxu/classification/gaoyonghan/models/gianlab--swin-tiny-patch4-window7-224-finetuned-skin-cancer/result/run_910b_001_002.
Dataset: HAM10000 (unspecified).
Full inference state: completed.
Unified evaluation command: /data/lijianxu/classification/evaluate.py --run-dir /data/lijianxu/classification/gaoyonghan/models/gianlab--swin-tiny-patch4-window7-224-finetuned-skin-cancer/result/run_910b_001_002.
Unified evaluation state: completed.
Top-1 accuracy: 72.1917%.
Top-5 accuracy: 98.1028%.
Balanced accuracy: 26.1394%.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
