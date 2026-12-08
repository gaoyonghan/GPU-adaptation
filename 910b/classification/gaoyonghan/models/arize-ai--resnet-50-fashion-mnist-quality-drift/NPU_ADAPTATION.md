# arize-ai--resnet-50-fashion-mnist-quality-drift NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 与 `inference/native/timing.py` 保留此模型的 Transformers 前向，使用 NPU 同步计时，校验独立冒烟的协议指纹。
- `inference/native/models.json` 固定图像和标签 gzip 的 SHA-256；`inference/output_format/classification_inventory.json` 更新为 910B 数据及索引路径。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/fashion_mnist/raw/t10k-images-idx3-ubyte.gz`
  - `/data/lijianxu/dataset/fashion_mnist/raw/t10k-labels-idx1-ubyte.gz`
  - `/data/lijianxu/classification/gaoyonghan/models/arize-ai--resnet-50-fashion-mnist-quality-drift/inference/native/indices/197.jsonl`

- 评测资格 `public_replacement`，standard Fashion-MNIST test, not quality_drift variant。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/arize-ai--resnet-50-fashion-mnist-quality-drift/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/arize-ai--resnet-50-fashion-mnist-quality-drift/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m197](result/run_smoke_002/m197/smoke/m197/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 86.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m197](result/run_910b_001/m197/full/m197/standardized_classification) | 10,000 | 10,000 | 82.4400% | 99.5500% | 81.8743% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:1 和 npu-e07。Fashion-MNIST 原测试图像与标签 gzip 均通过 A100 盘点 SHA-256 核对，10,000 条冻结索引标签逐条匹配。同步计时前后固定输入预测通过原运行器自检。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 90.0000%，A100 90.0000%，差 +0.0000 个百分点。Top-5 100.0000%，A100 100.0000%，差 +0.0000 个百分点。预测置信度的 10 个可比值，平均绝对差 0.00118694，最大 0.00730813。真类概率的 10 个可比值，平均绝对差 0.00158879，最大 0.00730813。
- 全量 10,000 张。Top-1 预测与 A100 一致 9,958/10,000，排序一致 9,452/10,000。Top-1 82.4400%，A100 82.4300%，差 +0.0100 个百分点。Top-5 99.5500%，A100 99.5400%，差 +0.0100 个百分点。预测置信度的 9,958 个可比值，平均绝对差 0.00255405，最大 0.080029。真类概率的 10,000 个可比值，平均绝对差 0.00226825，最大 0.080029。
- 910B 同步前向 36.668 秒，平均 3.667 ms/图。A100 归档前向 59.716 秒，平均 5.972 ms/图。原运行器记录耗时为 910B 53.992 秒、A100 79.872 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
