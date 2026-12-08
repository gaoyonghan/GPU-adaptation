# ibombonato--vit-age-classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_model.py` 和 `timing.py` 保留发布者的 Transformers 前向，使用 NPU 同步、峰值显存与独立冒烟状态校验。
- `inference/native/models.json` 和 `inference/output_format/classification_inventory.json` 使用本地索引、权重及类别映射。
- FairFace Parquet 的 910B 和 A100 文件 SHA-256 一致。以内容散列替代纳秒时间戳校验。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet`
  - `/data/lijianxu/classification/gaoyonghan/models/ibombonato--vit-age-classifier/inference/native/indices/190.jsonl`

- 评测资格 `conditional_filtered_proxy`，FairFace 0.25 validation，public_replacement。

- 评测数据 `/data/lijianxu/dataset/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/ibombonato--vit-age-classifier/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/ibombonato--vit-age-classifier/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m190](result/run_smoke/m190/smoke/m190/standardized_classification) | 10 | 10 | 40.0000% | —（unavailable_native_output_missing_top5） | 48.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m190](result/run_910b_001/m190/full/m190/standardized_classification) | 8,417 | 8,417 | 35.5352% | —（unavailable_native_output_missing_top5） | 37.6238% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910B`，设备 `npu:0`，环境 `npu-e07`。沿用 FairFace 代理评测。全量推理 10,954 张，保留历史的排除年龄段及 70+ 合并映射，统一评分覆盖 8,417 张。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 40.0000%，A100 40.0000%，差 +0.0000 个百分点。同类预测的置信度中 10 个可比值的平均绝对差 0.00161858，最大 0.00592524。
- 全量 8,417 张。Top-1 预测一致 8,401/8,417。910B Top-1 35.5352%，A100 35.5709%，差 -0.0356 个百分点。同类预测的置信度中 10,935 个可比值的平均绝对差 0.0015434，最大 0.124808。
- 10 类原生预测全量一致 10,935/10,954。历史统一评分包只提供 Top-1。
- 910B 同步前向 37.150 秒（3.391 ms/图），A100 归档前向 85.251 秒（7.783 ms/图）。
- 原生计时记录的整段耗时为 910B 58.021 秒，A100 105.970 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
