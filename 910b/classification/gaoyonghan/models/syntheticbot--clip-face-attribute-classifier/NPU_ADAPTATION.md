# syntheticbot--clip-face-attribute-classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 3 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

- 模型 `syntheticbot--clip-face-attribute-classifier`，清单第 48 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/FairFace/0.25`（validation Parquet）。

## 实际修改的文件

- `inference/entrypoint.json` 将支持设备声明为 `npu:N`。`inference/common.py` 校验并绑定单卡，移除闲置的 ONNX 运行记录分支。
- `inference/native/run_model.py` 仅执行指定 NPU 上的前向，使用 NPU 同步、事件计时和显存统计，保留原本的预处理、标签及 CPU 评分逻辑。
- 保留 FairFace 年龄、性别和种族三个分类头，使用原 CPU 指标。原显存字段改为 `peak_npu_memory_mib`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/syntheticbot/clip-face-attribute-classifier`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet`

- 评测资格 `native_registered_scope`，validation。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [age](result/run_smoke_010/smoke/m149/age/standardized_classification) | 10 | 10 | 80.0000% | —（unavailable_native_output_missing_top5） | 66.4286% |
| [gender](result/run_smoke_010/smoke/m149/gender/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |
| [race](result/run_smoke_010/smoke/m149/race/standardized_classification) | 10 | 10 | 50.0000% | —（unavailable_native_output_missing_top5） | 49.3333% |

**全量** [run_910b_044](result/run_910b_044) · [inference_output.json](result/run_910b_044/inference_output.json) · [evaluation_summary.json](result/run_910b_044/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [age](result/run_910b_044/full/m149/age/standardized_classification) | 10,954 | 10,954 | 59.1656% | —（unavailable_native_output_missing_top5） | 50.5750% |
| [gender](result/run_910b_044/full/m149/gender/standardized_classification) | 10,954 | 10,954 | 96.3758% | —（not_applicable_fewer_than_five_classes） | 96.3623% |
| [race](result/run_910b_044/full/m149/race/standardized_classification) | 10,954 | 10,954 | 73.2244% | —（unavailable_native_output_missing_top5） | 72.6296% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:3`，age Top-1 80.00%、Top-5 —；gender Top-1 100.00%、Top-5 —；race Top-1 50.00%、Top-5 —。
- 全量 `result/run_910b_044`，10,954 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:1`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_002`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| age | Top-1 | 59.184% | 59.166% | -0.018 |
| age | Macro-F1 | 50.611% | 50.575% | -0.036 |
| gender | Top-1 | 96.376% | 96.376% | 0.000 |
| gender | Macro-F1 | 96.362% | 96.362% | +0.000 |
| race | Top-1 | 73.215% | 73.224% | +0.009 |
| race | Macro-F1 | 72.633% | 72.630% | -0.003 |


固定输入取双方全量同序的前 10 个样本。
- age，`FairFace:validation:source-row:0` 至 `FairFace:validation:source-row:9`。Top-1 一致 10/10，已导出排序一致 10/10。 原结果只有类别排序，未导出逐类 logits。
- gender，`FairFace:validation:source-row:0` 至 `FairFace:validation:source-row:9`。Top-1 一致 10/10，已导出排序一致 10/10。 原结果只有类别排序，未导出逐类 logits。
- race，`FairFace:validation:source-row:0` 至 `FairFace:validation:source-row:9`。Top-1 一致 10/10，已导出排序一致 10/10。 原结果只有类别排序，未导出逐类 logits。
- 原生计时记录的模型前向，基线 61.54 图/秒，910B 314.48 图/秒。
- 运行记录墙钟分别为 299.42 秒和 105.46 秒，包含实际输入及结果记录开销。
- 本轮性能使用全量结果。限样冒烟的原生计时仍按完整数据集张数折算，冒烟样本和准确率以上述统一评测为准。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
