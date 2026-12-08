# aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

2026-12-06 · `npu-e07` · 单卡容器 `npu:0` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 在本次结果目录启动推理。`inference/common.py` 限定单张 `npu:N` 并隔离缓存。`inference/native/run_model.py` 使用 NPU Event、同步和显存统计，并在建立原评测样本后截取冒烟样本。`inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新运行设备、脚本校验值和依赖。
- 保留 `tf_model.h5` 到 PyTorch 的权重映射、官方 test 的 14 类过滤和原图预处理。`npu-e07` 增装 `h5py 3.16.0`，通过 `pip check` 和 H5 读取验证。
- 评测输入位于 `/data/lijianxu/dataset` 下的 `DeepFashion-Category-and-Attribute-Prediction-Benchmark/img/`、`Anno/list_category_cloth.txt`、`Anno/list_category_img.txt` 和 `Eval/list_eval_partition.txt`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/aalonso-developer/vit-base-patch16-224-in21k-clothing-classifier`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/DeepFashion-Category-and-Attribute-Prediction-Benchmark/Anno/list_category_cloth.txt`
  - `/data/lijianxu/dataset/DeepFashion-Category-and-Attribute-Prediction-Benchmark/Anno/list_category_img.txt`
  - `/data/lijianxu/dataset/DeepFashion-Category-and-Attribute-Prediction-Benchmark/Eval/list_eval_partition.txt`
  - `/data/lijianxu/dataset/DeepFashion-Category-and-Attribute-Prediction-Benchmark/img`

- 评测资格 `native_registered_scope`，official test。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m112](result/run_smoke/smoke/m112/standardized_classification) | 12 | 12 | 91.6667% | —（unavailable_native_output_missing_top5） | 95.6522% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m112](result/run_910b_001/full/m112/standardized_classification) | 32,692 | 32,692 | 63.0644% | —（unavailable_native_output_missing_top5） | 61.1169% |

### 已记录的固定输入、指标和性能对比

- `result/run_smoke` 完成 12 张，`result/run_910b_001` 完成 32,692 张。两次均用 `/data/lijianxu/classification/evaluate.py` 评分，并分别保存预测、指标和状态。
- 固定输入核对 A100 全量归档与 910B 冒烟中相同的前 12 张。图像文件的 SHA-256 一致，Top-1 预测一致 12/12，已记录的排名序列一致 12/12，A100 归档的逐图分数为空。
- 全量样本 ID、标签及顺序的 SHA-256 与 A100 `result/a100_full_20261117_111517` 归档一致。Top-1 为 63.0980% → 63.0644%（-0.0336 个百分点）。
- A100 → 910B 模型计时为 3.4333 → 0.6450 ms/张，端到端为 14.4987 → 1.0810 ms/张。两端全量 batch 均为 64。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
