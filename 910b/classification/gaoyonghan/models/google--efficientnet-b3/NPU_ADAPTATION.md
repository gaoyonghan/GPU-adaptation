# google--efficientnet-b3 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/pytorch_variant.py` 保留 A100 的 PyTorch FP32 EfficientNet 权重与原处理器，检查首次前向的参数、输入和输出位于指定 NPU。
- `inference/native/run_model.py` 读取解压验证集及冻结索引，检查样本、标签和 CRC32，并记录同步前向与显存。
- `inference/native/models.json` 记录 npu-e07 的运行包版本。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/index.json`
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
  - `/data/lijianxu/classification/gaoyonghan/models/google--efficientnet-b3/inference/native/pytorch_imagenet_index.json`

- 评测资格 `original_exact`。

- 评测数据 `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
- 评测数据 `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/google--efficientnet-b3/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/google--efficientnet-b3/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_smoke/m088/pytorch_fp32/standardized_classification) | 10 | 10 | 60.0000% | 100.0000% | 60.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_910b_001/m088/pytorch_fp32/standardized_classification) | 50,000 | 50,000 | 80.4360% | 95.3480% | 80.1916% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:3`，环境 `npu-e07`。对照 A100 同一 PyTorch FP32 变体。冻结的 50,000 张 ImageNet 验证图与标签经 CRC32 和索引校验。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 60.0000%，A100 60.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。
- 全量 50,000 张。Top-1 预测一致 49,995/50,000。完整保留排序一致 49,626/50,000。910B Top-1 80.4360%，A100 80.4380%，差 -0.0020 个百分点。Top-5 为 910B 95.3480%、A100 95.3460%。
- 归档逐样本预测提供类别排序或 Top-1。
- 910B 同步前向 106.701 秒（2.134 ms/图），A100 归档前向 100.596 秒（2.012 ms/图）。
- 910B 原生推理循环耗时 492.922 秒。A100 对应归档缺少同阶段计时。
- A100 前向计时取自 `SenseTime_A100_Jump` 上对应全量归档的 `m088/timing/full/process-337091.json`（6,250 次前向）。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
