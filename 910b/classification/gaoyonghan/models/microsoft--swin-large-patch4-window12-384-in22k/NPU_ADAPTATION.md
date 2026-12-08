# microsoft--swin-large-patch4-window12-384-in22k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/eval_imagenet1k_to_22k.py` 在指定 NPU 上运行，保留全输出类别与受限 999 类的两组排名，并记录同步前向。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
  - `/data/lijianxu/classification/gaoyonghan/models/microsoft--swin-large-patch4-window12-384-in22k/runtime_a100/assets/labels/imagenet22k_synsets.txt`

- 评测资格 `selected_proxy_scope`。

- 评测数据 `/data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val`
- 评测数据 `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/microsoft--swin-large-patch4-window12-384-in22k/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/microsoft--swin-large-patch4-window12-384-in22k/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m085](result/run_smoke/m085/standardized_classification) | 10 | 10 | 60.0000% | 100.0000% | 66.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m085](result/run_910b_001/m085/standardized_classification) | 4,995 | 4,995 | 43.8438% | 64.8649% | 49.0859% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:2`，环境 `npu-e07`。沿用每个可映射类别最多 5 张的 ImageNet-1K 到 22K 协议，共 4,995 张。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 60.0000%，A100 60.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。
- 全量 4,995 张。Top-1 预测一致 4,989/4,995。完整保留排序一致 4,889/4,995。910B Top-1 43.8438%，A100 43.8438%，差 +0.0000 个百分点。Top-5 为 910B 64.8649%、A100 64.8649%。
- 受限 999 类 Top-1 为 910B 65.0450%、A100 65.0450%。Top-5 为 910B 76.7568%、A100 76.7568%。
- 归档逐样本预测提供类别排序或 Top-1。
- 910B 同步前向 40.912 秒（8.190 ms/图），A100 归档前向 132.425 秒（26.512 ms/图）。
- 原生计时记录的整段耗时为 910B 95.389 秒，A100 303.789 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
