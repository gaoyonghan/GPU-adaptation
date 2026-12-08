# small-models-for-glam--historical-illustration-detector NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/pytorch_variant.py、run_m83_imagein.py、run_m83_imagein.sh、setup_m83_env.sh。沿用 A100 重跑所得 FP32 PyTorch 权重与慢速图像处理器。旧 ONNX/Optimum 入口转调 NPU 路径，数据读取及 CPU 评分函数原样保留。全量覆盖 1,896 条已发布的 ImageIN 记录。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00000-of-00004.parquet`
  - `/data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00001-of-00004.parquet`
  - `/data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00002-of-00004.parquet`
  - `/data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00003-of-00004.parquet`

- 评测资格 `existing_protocol_not_officially_verified`。

- 数据或索引 /data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00000-of-00004.parquet
- 数据或索引 /data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00001-of-00004.parquet
- 数据或索引 /data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00002-of-00004.parquet
- 数据或索引 /data/lijianxu/dataset/imagein_holdout_unpublished/data/train-00003-of-00004.parquet
- 冒烟 [run_smoke_002](/data/lijianxu/classification/gaoyonghan/models/small-models-for-glam--historical-illustration-detector/result/run_smoke_002/evaluation_summary.json)
- 全量 [run_910b_002](/data/lijianxu/classification/gaoyonghan/models/small-models-for-glam--historical-illustration-detector/result/run_910b_002/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_smoke_002/m083/pytorch_fp32/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_002](result/run_910b_002) · [inference_output.json](result/run_910b_002/inference_output.json) · [evaluation_summary.json](result/run_910b_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_910b_002/m083/pytorch_fp32/standardized_classification) | 1,896 | 1,896 | 97.3629% | —（not_applicable_fewer_than_five_classes） | 96.5034% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:1，npu-e07。统一评测口径标记为 existing_protocol_not_officially_verified。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。20 个按类别对齐的 logits的平均绝对差 0.00647871，最大 0.0233524。
- 全量共 1,896 张。Top-1 预测一致 1,895/1,896。910B Top-1 97.3629%，A100 97.4156%，差 -0.0527 个百分点。3,792 个按类别对齐的 logits的平均绝对差 0.00754848，最大 0.0795314。
- 910B 同步前向 15.049 秒（7.937 ms/图），A100 前向 16.185 秒（8.536 ms/图）。
- A100 前向取自 SenseTime_A100_Jump 的 m083/timing/full/process-357093.json，计入 1,896 次模型前向。
- 910B 原生计时 258.656 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
