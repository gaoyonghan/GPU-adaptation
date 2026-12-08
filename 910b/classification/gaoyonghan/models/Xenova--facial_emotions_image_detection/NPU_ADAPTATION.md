# Xenova--facial_emotions_image_detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/pytorch_variant.py`、`inference/native/run_model.py` 与 `inference/native/timing.py` 只在 NPU 上运行已确认的 PyTorch FP32 权重路径。
- `inference/native/models.json` 固定 ZIP 的 SHA-256；`inference/output_format/classification_inventory.json` 更新为 910B 数据及索引路径。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/facial_emotions/raw/facial-emotion-expressions.zip`
  - `/data/lijianxu/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/inference/native/indices/173.jsonl`

- 评测资格 `public_replacement`，validation, one archive tree only (exclude duplicate images/images tree)。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_repair_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_smoke_002/m173/pytorch_fp32/standardized_classification) | 10 | 10 | 70.0000% | 100.0000% | 63.0952% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [pytorch_fp32](result/run_910b_001/m173/pytorch_fp32/standardized_classification) | 7,066 | 7,066 | 87.8998% | 99.8585% | 88.3759% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:3 和 npu-e07。沿用 A100 的上游 PyTorch FP32 safetensors 路径，并验证参数、输入及输出均在指定 NPU。ZIP 与 A100 盘点 SHA-256 一致，7,066 条冻结成员大小和 CRC32 一致。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 70.0000%，A100 70.0000%，差 +0.0000 个百分点。Top-5 100.0000%，A100 100.0000%，差 +0.0000 个百分点。预测置信度的 10 个可比值，平均绝对差 0.00134543，最大 0.00620955。真类概率的 10 个可比值，平均绝对差 0.00130594，最大 0.00620955。
- 全量 7,066 张。Top-1 预测与 A100 一致 7,048/7,066，排序一致 6,791/7,066。Top-1 87.8998%，A100 87.8290%，差 +0.0708 个百分点。Top-5 99.8585%，A100 99.8585%，差 +0.0000 个百分点。预测置信度的 7,048 个可比值，平均绝对差 0.00264915，最大 0.0466846。真类概率的 7,066 个可比值，平均绝对差 0.00243383，最大 0.0466846。
- 910B 同步前向 23.833 秒，平均 3.373 ms/图。A100 归档前向 67.219 秒，平均 9.513 ms/图。原运行器记录耗时为 910B 35.209 秒、A100 81.317 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
