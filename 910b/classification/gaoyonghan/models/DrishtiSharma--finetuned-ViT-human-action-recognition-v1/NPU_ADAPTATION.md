# DrishtiSharma--finetuned-ViT-human-action-recognition-v1 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

2026-12-06 · `npu-e07` · 四卡容器 `npu:0` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py`、`inference/entrypoint.json`、`inference/native/run_model.py` 改用单张 NPU 和本地 HAR test Parquet，并隔离运行缓存。
- `inference/native/engine.py` 改用 NPU BF16 autocast、同步及显存统计，沿用 torchvision Resize/CenterCrop、15 类排名和预测格式。历史测试集的 5,400 条标签均为 calling。

- 评测输入为 `/data/lijianxu/dataset/har_test`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/har_test`

- 评测资格 `original_protocol_incomplete`，dataset/har_test · Bingsu/Human_Action_Recognition official test (5400 images)，public_replacement。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/standardized_classification) | 12 | 12 | 0.0000% | 50.0000% | 0.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/standardized_classification) | 5,400 | 5,400 | 7.8148% | 42.2222% | 14.4967% |

### 已记录的固定输入、指标和性能对比

- 固定输入核对了与 A100 归档一致的前 12 个样本。两端 Parquet 文件 SHA-256 相同，Top-1 和有序 Top-5 逐项一致。Top-1 得分均值相差约 0.00195。冒烟按原脚本等距抽样，此对照取自两端全量记录。
- 独立冒烟 `result/run_smoke` 完成 12 个样本。全量 `result/run_910b_001` 完成 5,400 个样本。两次均用 `/data/lijianxu/classification/evaluate.py` 完成评分并保存预测、指标和状态。
- A100 → 910B 的 Top-1 为 7.7778% → 7.8148%（+0.0370 个百分点）。Top-5 42.1852% → 42.2222%（+0.0370 个百分点）。
- 同步计时含输入传输、前向和排名，A100 → 910B 为 0.477 → 0.545 ms/张，吞吐 2,097.94 → 1,834.67 张/秒。
- 全量样本 ID、标签和顺序的 SHA-256 与 A100 归档一致。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
