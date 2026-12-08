# haywoodsloan--ai-image-detector-dev-deploy NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_model.py` 在指定 NPU 运行 SwinV2，维护原生逐图概率、九生成器平衡准确率与 CPU 评分。
- `inference/native/models.json` 记录 npu-e07 的运行包版本。校验冻结样本的 ZIP 成员 CRC32，冒烟固定选取每组一张。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/synthbuster_eval/synthbuster.zip`
  - `/data/lijianxu/dataset/raise_tiff_x300_kaggle/raise_tiff_x300_kaggle.zip`
  - `/data/lijianxu/dataset/prepared/synthraise_index/index.json`

- 评测资格 `public_replacement`。

- 评测数据 `/data/lijianxu/dataset/prepared/synthraise_index/index.json`
- 评测数据 `/data/lijianxu/dataset/synthbuster_eval/synthbuster.zip`
- 评测数据 `/data/lijianxu/dataset/raise_tiff_x300_kaggle/raise_tiff_x300_kaggle.zip`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/haywoodsloan--ai-image-detector-dev-deploy/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/haywoodsloan--ai-image-detector-dev-deploy/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m95-ai-image-detector-dev-deploy](result/run_smoke/m095/m95-ai-image-detector-dev-deploy/standardized_classification) | 10 | 10 | 70.0000% | —（not_applicable_fewer_than_five_classes） | 60.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m95-ai-image-detector-dev-deploy](result/run_910b_001/m095/m95-ai-image-detector-dev-deploy/standardized_classification) | 3,000 | 3,000 | 66.8667% | —（not_applicable_fewer_than_five_classes） | 56.0941% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910B`，设备 `npu:0`，环境 `npu-e07`。沿用 9 个生成器各 300 张及 300 张 RAISE 真图的代理集，共 3,000 张。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 70.0000%，A100 70.0000%，差 +0.0000 个百分点。合成图概率中 10 个可比值的平均绝对差 0.000782593，最大 0.00519031。
- 全量 3,000 张。Top-1 预测一致 2,997/3,000。910B Top-1 66.8667%，A100 66.8333%，差 +0.0333 个百分点。合成图概率中 3,000 个可比值的平均绝对差 0.000449672，最大 0.0904472。
- 九生成器平均平衡准确率为 910B 75.6667%，A100 75.7963%。
- 910B 同步前向 18.072 秒（6.024 ms/图），A100 归档前向 42.407 秒（14.136 ms/图）。
- 同一原生运行器端到端耗时记录为 910B 333.765 秒，A100 1113.923 秒。
- A100 前向计时取自 `SenseTime_A100_Jump` 上对应全量归档的 `m095/timing/full/process-337785.json`（375 次前向）。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
