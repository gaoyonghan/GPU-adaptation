# Pavarissy--ConvNextV2-large-DogBreed NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。 权重校验记录写入对应结果目录。
- `inference/native.py` 将原 Transformers pipeline 放到指定 NPU，改用同步前向计时及 NPU 显存统计。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/dogImages/dogImages/test`

- 评测资格 `independent_udacity_dogimages_test`，Udacity dogImages/test，test。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/Pavarissy--ConvNextV2-large-DogBreed/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/Pavarissy--ConvNextV2-large-DogBreed/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `run_002`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke_002](result/run_smoke_002/score_classification) | 10 | 10 | 90.0000% | —（unavailable_native_output_missing_top5） | 96.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/score_classification) | 836 | 836 | 91.2679% | —（unavailable_native_output_missing_top5） | 89.8821% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:1 和 npu-e07。沿用 ConvNextV2 作者 pipeline 和 8 张一批。保留 Udacity dogImages 原测试集和原 Top-1 输出。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 90.0000%，A100 90.0000%，差 +0.0000 个百分点。原生分数的 10 个可比值，平均绝对差 0.00147167，最大 0.00480831。
- 全量 836 张。Top-1 预测与 A100 一致 835/836，排序一致 835/836。Top-1 91.2679%，A100 91.3876%，差 -0.1196 个百分点。原生分数的 835 个可比值，平均绝对差 0.00131792，最大 0.011114。
- 910B 同步前向 3.487 秒，平均 4.172 ms/图。A100 归档前向 5.482 秒，平均 6.558 ms/图。原运行器记录耗时为 910B 11.944 秒、A100 19.767 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
