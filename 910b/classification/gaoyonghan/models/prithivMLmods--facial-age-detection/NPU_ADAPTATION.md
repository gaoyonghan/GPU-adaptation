# prithivMLmods--facial-age-detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_m99.py、run_m99.sh、models_m99.json。保留发布者模型卡中的逐图推理函数、显示舍入和 CPU 评分，使用 NPU 同步计时。全量独立覆盖 9,165 张作者公开训练划分。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/faceage_holdout_unpublished/dataset/0000.parquet`

- 评测资格 `existing_protocol_not_officially_verified`。

- 数据或索引 /data/lijianxu/dataset/faceage_holdout_unpublished/dataset/0000.parquet
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/prithivMLmods--facial-age-detection/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/prithivMLmods--facial-age-detection/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [smoke_check](result/run_smoke/m099/smoke/run_20261205_171124_334041/smoke_check/standardized_classification) | 10 | 10 | 100.0000% | —（unavailable_native_output_missing_top5） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [evaluation](result/run_910b_001/m099/full/run_20261205_171220_914208/evaluation/standardized_classification) | 9,165 | 9,165 | 82.2477% | —（unavailable_native_output_missing_top5） | 79.7103% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910B 的 npu:0，npu-e07。统一评测口径标记为 existing_protocol_not_officially_verified。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。80 个按类别对齐的 logits的平均绝对差 3.23165e-06，最大 1.52588e-05。
- 全量共 9,165 张。Top-1 预测一致 9,165/9,165。910B Top-1 82.2477%，A100 82.2477%，差 +0.0000 个百分点。73,320 个按类别对齐的 logits的平均绝对差 2.89827e-06，最大 5.76973e-05。
- 910B 同步前向 41.214 秒（4.497 ms/图），A100 前向 76.732 秒（8.372 ms/图）。
- A100 前向取自 SenseTime_A100_Jump 的 m099/timing/full/calls-356068.jsonl，计入 9,165 次模型前向。
- 910B 原生计时 77.540 秒，A100 原生计时 133.111 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
