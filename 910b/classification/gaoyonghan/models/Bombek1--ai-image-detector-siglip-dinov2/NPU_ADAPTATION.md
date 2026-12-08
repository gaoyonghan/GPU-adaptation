# Bombek1--ai-image-detector-siglip-dinov2 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

额外使用容器共享 PEFT 0.14.0，路径由原生入口配置

2026-12-06 · `npu-e07` · 单卡容器 `npu:0`（物理卡 7） · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 和 `inference/common.py` 限定单张 `npu:N`，并在各自结果目录运行原生脚本和标准化导出。
- `inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新设备、脚本校验值和依赖。
- `inference/native/run_model.py` 使用 NPU Event、同步与显存统计，保留 SigLIP2 与 DINOv2 双分支、LoRA、BF16 autocast、sigmoid 和 0.5 阈值。npu-e07 复用已有的 PEFT 0.14.0，原归档依赖声明为 0.15.1。检查点的键全部匹配。修复仅含真实图的冒烟集打印空 AUROC 的问题。

- 评测输入为 `/data/lijianxu/dataset/AIGCDetectionBenchmark/test`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/Bombek1/ai-image-detector-siglip-dinov2`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/AIGCDetectionBenchmark/test`

- 评测资格 `native_registered_scope`，test。

## 验证结果

**冒烟** [run_smoke_003](result/run_smoke_003) · [inference_output.json](result/run_smoke_003/inference_output.json) · [evaluation_summary.json](result/run_smoke_003/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m151](result/run_smoke_003/smoke/m151/standardized_classification) | 12 | 12 | 91.6667% | —（not_applicable_fewer_than_five_classes） | 95.6522% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m151](result/run_910b_001/full/m151/standardized_classification) | 152,598 | 152,598 | 88.5221% | —（not_applicable_fewer_than_five_classes） | 88.5076% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。源图 SHA-256 和 Top-1 逐项一致，均为 11/12。12 张均来自真实类，冒烟 AUROC 无定义。归档未保存标准化逐类分数。
- 独立冒烟 `result/run_smoke_003` 完成 12 个样本。全量 `result/run_910b_001` 完成 152,598 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 88.5149% → 88.5221%（+0.0072 个百分点）。
- 模型计时 A100 → 910B 为 16.2380 → 13.1418 ms/张，端到端为 18.1440 → 14.1326 ms/张。两端 batch 分别为 256 和 128。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
