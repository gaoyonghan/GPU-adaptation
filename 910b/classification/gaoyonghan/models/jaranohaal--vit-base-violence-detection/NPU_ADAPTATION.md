# jaranohaal--vit-base-violence-detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_m94.py` 和 `models_m94.json` 改用 npu-e07 的 timm 1.0.15 与单卡 NPU，校验冻结权重、测试划分和图像内容。保持作者变换及 `eval_violence`，记录同步前向。
- `inference/native/run_m94.sh` 加载 CANN 和 npu-e07，并调用模型入口。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/violence_images_11k/new_violence`

- 评测资格 `existing_protocol_not_officially_verified`。

- 评测数据 `/data/lijianxu/dataset/violence_images_11k/new_violence`
- 评测数据 `/data/lijianxu/dataset/violence_images_11k/real-life-violence-situations.zip`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/jaranohaal--vit-base-violence-detection/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/jaranohaal--vit-base-violence-detection/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [smoke_check](result/run_smoke/m094/smoke/run_20261205_162502_405373/smoke_check/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [evaluation](result/run_910b_001/m094/full/run_20261205_162531_977645/evaluation/standardized_classification) | 1,660 | 1,660 | 98.7952% | —（not_applicable_fewer_than_five_classes） | 98.7891% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:2`，环境 `npu-e07`。严格加载发布者权重。固定测试划分 1,660 张，保留归档披露的跨划分重复样本。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。按类别对齐的 logits中 20 个可比值的平均绝对差 0.000649387，最大 0.00135553。
- 全量 1,660 张。Top-1 预测一致 1,660/1,660。910B Top-1 98.7952%，A100 98.7952%，差 +0.0000 个百分点。按类别对齐的 logits中 3,320 个可比值的平均绝对差 0.000932481，最大 0.023341。
- 沿用 A100 的固定评测协议。该评测结果的官方可比性尚未核实。
- 910B 同步前向 4.171 秒（2.512 ms/图）。A100 归档缺少独立前向计时。
- 原生计时记录的整段耗时为 910B 10.595 秒，A100 29.131 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
