# StephanAkkerman--chart-recognizer NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

2026-12-06 · `npu-e07` · 四卡容器 `npu:3` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 和 `inference/common.py` 限定单张 `npu:N`，并将运行缓存和日志放在对应结果目录。
- `inference/entrypoint.json`、`inference/models.json`、`inference/environment.json`、`requirements.txt` 更新设备、脚本校验值和依赖。
- `inference/native/run_model.py` 使用 NPU Event、同步与显存统计，移除 CUDA/cuDNN 和 CPU 推理分支，保留 FP32、原预处理和原评测算法。 沿用 CIS ZIP 的成员顺序、文件名前缀标签和 EfficientNet-B0 处理器，CPU 汇总混淆矩阵，58501 张均可解码。

- 评测输入为 `/data/lijianxu/dataset/HVPD/CIS.zip`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/StephanAkkerman/chart-recognizer`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/HVPD/CIS.zip`

- 评测资格 `native_registered_scope`。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m120](result/run_smoke_002/smoke/m120/standardized_classification) | 12 | 12 | 50.0000% | —（not_applicable_fewer_than_five_classes） | 66.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m120](result/run_910b_001/full/m120/standardized_classification) | 58,501 | 58,501 | 79.5781% | —（not_applicable_fewer_than_five_classes） | 75.2354% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。12 个 ZIP 成员的内容 SHA-256 和 Top-1 逐项一致。全量成员名称、大小和 CRC 顺序核验一致。
- 独立冒烟 `result/run_smoke_002` 完成 12 个样本。全量 `result/run_910b_001` 完成 58,501 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 79.5815% → 79.5781%（-0.0034 个百分点）。
- 模型计时 A100 → 910B 为 0.3472 → 0.2938 ms/张，端到端为 14.4829 → 4.8030 ms/张。两端 batch 均为 256。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
