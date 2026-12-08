# farleyknight-org-username--vit-base-mnist NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

Model: farleyknight-org-username--vit-base-mnist.

## 实际修改的文件

Files used by the NPU path: inference/native/run_model.py and inference/models.json.
inference/native/run_model.py completed the full inference phase on npu:0.
inference/models.json declares NPU-only device capability: yes.
The existing preprocessing, label mapping, prediction format, and standardized classification output were retained.
The run used the npu-e07 Python environment and the existing CANN 8.5.0 and torch-npu runtime without the A100 CUDA environment.

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/farleyknight-org-username/vit-base-mnist`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/mnist`

- 评测资格 `native_registered_scope`，test。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m136](result/run_smoke/smoke/m136/standardized_classification) | 12 | 12 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m136](result/run_910b_001/full/m136/standardized_classification) | 10,000 | 10,000 | 99.2100% | 100.0000% | 99.1962% |

### 已记录的固定输入、指标和性能对比

Result directory: /data/lijianxu/classification/gaoyonghan/models/farleyknight-org-username--vit-base-mnist/result/run_910b_001.
Dataset: MNIST (test).
Full inference state: completed.
Unified evaluation command: /data/lijianxu/classification/evaluate.py --run-dir /data/lijianxu/classification/gaoyonghan/models/farleyknight-org-username--vit-base-mnist/result/run_910b_001.
Unified evaluation state: completed.
Top-1 accuracy: 99.2100%.
Top-5 accuracy: 100.0000%.
Balanced accuracy: 99.1938%.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
