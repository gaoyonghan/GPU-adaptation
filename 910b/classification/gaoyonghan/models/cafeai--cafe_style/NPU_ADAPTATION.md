# cafeai--cafe_style NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

2026-12-06 · `npu-e07` · `SenseTime_910Bx4_hld` `npu:2` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 在本次结果目录启动推理。`inference/common.py` 限定单张 `npu:N` 并隔离缓存。`inference/native/run_model.py` 使用 NPU Event、同步和显存统计，并在建立原评测样本后截取冒烟样本。`inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新运行设备、脚本校验值和依赖。
- 保留五类标签、原图像处理器及 Top-3 口径。
- 评测输入位于 `/data/lijianxu/dataset` 下的 `cafe_style_classsfication/manifest.csv` 及五类图片目录。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/cafeai/cafe_style`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/cafe_style_classsfication`

- 评测资格 `native_registered_scope`，full_local_dataset。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m137](result/run_smoke/smoke/m137/standardized_classification) | 12 | 12 | 100.0000% | —（unavailable_native_output_missing_top5） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m137](result/run_910b_001/full/m137/standardized_classification) | 250 | 250 | 48.8000% | —（unavailable_native_output_missing_top5） | 41.3904% |

### 已记录的固定输入、指标和性能对比

- `result/run_smoke` 完成 12 张，`result/run_910b_001` 完成 250 张。两次均用 `/data/lijianxu/classification/evaluate.py` 评分，并分别保存预测、指标和状态。
- 固定输入核对 A100 全量归档与 910B 冒烟中相同的前 12 张。图像文件的 SHA-256 一致，Top-1 预测一致 12/12，已记录的排名序列一致 12/12，A100 归档的逐图分数为空。
- 全量样本 ID、标签及顺序的 SHA-256 与 A100 `result/a100_full_20261117_111517` 归档一致。Top-1 为 49.2000% → 48.8000%（-0.4000 个百分点）。
- A100 → 910B 模型计时为 12.1073 → 6.3461 ms/张，端到端为 34.0190 → 21.3917 ms/张。两端全量 batch 均为 16。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
