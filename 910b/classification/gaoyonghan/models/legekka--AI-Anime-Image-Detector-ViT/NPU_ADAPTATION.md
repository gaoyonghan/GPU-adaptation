# legekka--AI-Anime-Image-Detector-ViT NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/m076_fixed.py` 在指定 NPU 执行原 Transformers 处理器、前向和 softmax，保留冻结的 3,000 张、图像散列校验、原标签和 CPU 指标。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/m76_animedl_test_v1/prepared`
  - `/data/lijianxu/classification/gaoyonghan/models/legekka--AI-Anime-Image-Detector-ViT/inference/native/m076_samples.jsonl`

- 评测资格 `existing_protocol_not_officially_verified`。

- 评测数据 `/data/lijianxu/dataset/m76_animedl_test_v1/prepared`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/legekka--AI-Anime-Image-Detector-ViT/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/legekka--AI-Anime-Image-Detector-ViT/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m076](result/run_smoke/m076/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m076](result/run_910b_001/m076/standardized_classification) | 3,000 | 3,000 | 84.7333% | —（not_applicable_fewer_than_five_classes） | 84.5812% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:2`，环境 `npu-e07`。沿用 AnimeDL-2M 固定代理集 3,000 张，按冻结相对路径与内容校验，保留原生成器统计。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。AI 图概率中 10 个可比值的平均绝对差 3.03102e-05，最大 0.000122694。
- 全量 3,000 张。Top-1 预测一致 2,999/3,000。910B Top-1 84.7333%，A100 84.7667%，差 -0.0333 个百分点。AI 图概率中 3,000 个可比值的平均绝对差 0.000305164，最大 0.00677359。
- 沿用 A100 的固定评测协议。该评测结果的官方可比性尚未核实。
- 910B 同步前向 17.353 秒（5.784 ms/图），A100 归档前向 16.177 秒（5.392 ms/图）。
- 原生计时记录的整段耗时为 910B 89.410 秒，A100 468.908 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
