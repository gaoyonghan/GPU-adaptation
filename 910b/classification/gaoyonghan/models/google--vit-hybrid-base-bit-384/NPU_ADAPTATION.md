# google--vit-hybrid-base-bit-384 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_model.py` 和 `timing.py` 保留发布者的 Transformers 前向，使用 NPU 同步、峰值显存与独立冒烟状态校验。
- `inference/native/models.json` 和 `inference/output_format/classification_inventory.json` 使用本地索引、权重及类别映射。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/classification/gaoyonghan/models/google--vit-hybrid-base-bit-384/inference/native/indices/198.jsonl`

- 评测资格 `original_exact`，ImageNet-1K validation。

- 评测数据 `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/google--vit-hybrid-base-bit-384/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/google--vit-hybrid-base-bit-384/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m198](result/run_smoke/m198/smoke/m198/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 80.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m198](result/run_910b_001/m198/full/m198/standardized_classification) | 50,000 | 50,000 | 85.0080% | 97.3160% | 84.8641% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:0`，环境 `npu-e07`。冻结 ImageNet-1K 验证集 50,000 张，保持 ViTHybrid 与 BiT 的原前向及处理器。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 80.0000%，A100 80.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。同类预测的置信度中 10 个可比值的平均绝对差 0.000869817，最大 0.00518572。真实类别概率中 10 个可比值的平均绝对差 0.000872393，最大 0.00518572。
- 全量 50,000 张。Top-1 预测一致 49,969/50,000。完整保留排序一致 48,850/50,000。910B Top-1 85.0080%，A100 84.9980%，差 +0.0100 个百分点。Top-5 为 910B 97.3160%、A100 97.3100%。同类预测的置信度中 49,969 个可比值的平均绝对差 0.000579508，最大 0.0160127。真实类别概率中 50,000 个可比值的平均绝对差 0.00048022，最大 0.0158195。
- 910B 同步前向 500.116 秒（10.002 ms/图），A100 归档前向 1378.088 秒（27.562 ms/图）。
- 原生计时记录的整段耗时为 910B 1065.444 秒，A100 3216.860 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
