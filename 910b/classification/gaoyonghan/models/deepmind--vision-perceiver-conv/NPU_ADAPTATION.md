# deepmind--vision-perceiver-conv NPU 适配记录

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
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/classification/gaoyonghan/models/deepmind--vision-perceiver-conv/inference/native/indices/188.jsonl`

- 评测资格 `original_exact`，ImageNet-1K validation。

- 评测数据 `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/deepmind--vision-perceiver-conv/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/deepmind--vision-perceiver-conv/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m188](result/run_smoke/m188/smoke/m188/standardized_classification) | 10 | 10 | 50.0000% | 70.0000% | 50.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m188](result/run_910b_001/m188/full/m188/standardized_classification) | 50,000 | 50,000 | 49.9820% | 70.6040% | 51.3360% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:0` 和 `npu-e07`。读取已解压 ImageNet-1K 和原冻结索引。全量检查 50,000 张的 CRC32，保留 Perceiver 原处理器和推理逻辑。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 50.0000%，历史参照 50.0000%，差 +0.0000 个百分点。Top-5 70.0000%，历史参照 70.0000%，差 +0.0000 个百分点。预测置信度（仅同一预测类别）的 10 个可比值，平均绝对差 0.000606194，最大 0.00141865。真类概率的 10 个可比值，平均绝对差 0.000391019，最大 0.00146988。
- 全量 50,000 张。Top-1 预测与历史参照一致 49,865/50,000，排序一致 47,864/50,000。Top-1 49.9820%，历史参照 49.9640%，差 +0.0180 个百分点。Top-5 70.6040%，历史参照 70.6020%，差 +0.0020 个百分点。预测置信度（仅同一预测类别）的 49,865 个可比值，平均绝对差 0.00116613，最大 0.0245601。真类概率的 50,000 个可比值，平均绝对差 0.000566738，最大 0.0245601。
- 910B 同步前向 916.216 秒，平均 18.324 ms/图。历史参照前向 4248.640 秒，平均 84.973 ms/图。原运行器记录耗时为 910B 1302.199 秒、历史参照 6327.165 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
