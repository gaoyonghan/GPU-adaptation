# gerhardien--face-emotion NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 和 `inference/native/timing.py` 保留本模型的 Transformers 前向，改用 NPU 同步和显存统计，并在全量阶段核对独立冒烟状态。
- `inference/native/models.json` 与 `inference/output_format/classification_inventory.json` 固定 910B 本地索引和评测路径。使用归档时按文件内容校验。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/fer2013_jeneral/raw/test.pt`
  - `/data/lijianxu/classification/gaoyonghan/models/gerhardien--face-emotion/inference/native/indices/175.jsonl`

- 评测资格 `original_protocol_incomplete`，Jeneral test; four supported labels。

- 评测数据 `/data/lijianxu/dataset/datasets_171_200/fer2013_jeneral/raw/test.pt`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/gerhardien--face-emotion/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/gerhardien--face-emotion/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m175](result/run_smoke/m175/smoke/m175/standardized_classification) | 10 | 10 | 50.0000% | —（not_applicable_fewer_than_five_classes） | 46.9697% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m175](result/run_910b_001/m175/full/m175/standardized_classification) | 5,212 | 5,212 | 75.5564% | —（not_applicable_fewer_than_five_classes） | 73.1386% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910B` 使用 `npu:0` 和 `npu-e07`。沿用 Jeneral FER 样本读取器、冻结索引、原标签和预处理。固定已用的 test.pt 内容哈希。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 50.0000%，历史参照 50.0000%，差 +0.0000 个百分点。预测置信度（仅同一预测类别）的 10 个可比值，平均绝对差 0.00104818，最大 0.00257504。真类概率的 10 个可比值，平均绝对差 0.000886517，最大 0.00274907。
- 全量 5,212 张。Top-1 预测与历史参照一致 5,207/5,212，排序一致 5,192/5,212。Top-1 75.5564%，历史参照 75.6332%，差 -0.0767 个百分点。预测置信度（仅同一预测类别）的 5,207 个可比值，平均绝对差 0.000781639，最大 0.0121727。真类概率的 5,212 个可比值，平均绝对差 0.000695921，最大 0.0121727。
- 910B 同步前向 17.723 秒，平均 3.401 ms/图。历史参照前向 34.807 秒，平均 6.678 ms/图。原运行器记录耗时为 910B 26.591 秒、历史参照 44.187 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
