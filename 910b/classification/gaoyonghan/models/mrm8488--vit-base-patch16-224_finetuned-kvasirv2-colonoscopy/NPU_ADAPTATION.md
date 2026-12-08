# mrm8488--vit-base-patch16-224_finetuned-kvasirv2-colonoscopy NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

Model: mrm8488--vit-base-patch16-224_finetuned-kvasirv2-colonoscopy.

## 实际修改的文件

Files used by the NPU path: inference/native/run_model.py and inference/models.json.
inference/native/run_model.py completed the full inference phase on npu:0.
inference/models.json declares NPU-only device capability: yes.
The existing preprocessing, label mapping, prediction format, and standardized classification output were retained.
The run used the npu-e07 Python environment and the existing CANN 8.5.0 and torch-npu runtime without the A100 CUDA environment.

- `inference/native/run_model.py`。修正原生入口的冒烟限样。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/mrm8488/vit-base-patch16-224_finetuned-kvasirv2-colonoscopy`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/Kvasir_V2/kvasir-dataset-v2`

- 评测资格 `native_registered_scope`，local_800_image_test_candidate。

## 验证结果

**冒烟** [run_smoke_011](result/run_smoke_011) · [inference_output.json](result/run_smoke_011/inference_output.json) · [evaluation_summary.json](result/run_smoke_011/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m157](result/run_smoke_011/smoke/m157/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m157](result/run_910b_001/full/m157/standardized_classification) | 800 | 800 | 97.0000% | 100.0000% | 96.9958% |

本次独立冒烟与全量的对应 10 张输入逐项比对，Top-1 与 Top-5 顺序均一致 10/10。

### 已记录的固定输入、指标和性能对比

Result directory: /data/lijianxu/classification/gaoyonghan/models/mrm8488--vit-base-patch16-224_finetuned-kvasirv2-colonoscopy/result/run_910b_001.
Dataset: Kvasir-v2 (local_800_image_test_candidate).
Full inference state: completed.
Unified evaluation command: /data/lijianxu/classification/evaluate.py --run-dir /data/lijianxu/classification/gaoyonghan/models/mrm8488--vit-base-patch16-224_finetuned-kvasirv2-colonoscopy/result/run_910b_001.
Unified evaluation state: completed.
Top-1 accuracy: 97.0000%.
Top-5 accuracy: 100.0000%.
Balanced accuracy: 97.0000%.

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
