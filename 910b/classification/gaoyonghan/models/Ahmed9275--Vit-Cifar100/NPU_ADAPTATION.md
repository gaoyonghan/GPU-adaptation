# Ahmed9275--Vit-Cifar100 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py 和 inference/entrypoint.json，选择单个 npu:x，分开保存冒烟和全量结果。
- 修改 inference/run_model.py、inference/timing.py 和 inference/models.json，使用 NPU FP32、同步前向计时和显存统计。保留 CIFAR-100 冻结索引、Transformers 处理器和 CPU 指标。
- 修改 requirements.txt，移除 NVIDIA wheel 和 Triton，记录 PyTorch、torch-npu、torchvision、PyArrow 的运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/cifar100/raw/cifar100/test-00000-of-00001.parquet`
  - `/data/lijianxu/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/inference/indices/195.jsonl`

- 评测资格 `original_exact`，CIFAR100 test, 10000。

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/result/run_smoke
- 全量 /data/lijianxu/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/result/run_910b_001
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m195](result/run_smoke/smoke/m195/standardized_classification) | 10 | 10 | 70.0000% | 100.0000% | 66.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m195](result/run_910b_001/full/m195/standardized_classification) | 10,000 | 10,000 | 89.8400% | 98.6500% | 89.8953% |

### 已记录的固定输入、指标和性能对比

- 冒烟 10 张，Top-1 70.0000%，Top-5 100.0000%。全量 10,000 张，Top-1 89.8400%，Top-5 98.6500%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 9/10（90.0000%）。confidence 的 10 个可比值平均绝对差 0.000249，最大 0.0012。true_probability 的 10 个可比值平均绝对差 0.000234，最大 0.00107。
  全量。按样本 ID 对齐 A100 归档，10,000 条标签一致，Top-1 预测一致 9,996/10,000（99.9600%）。Top-5 排序一致 9,875/10,000（98.7500%）。A100 Top-1 89.8500%，Top-5 98.6600%。指标变化 Top-1 -0.0100、Top-5 -0.0100 个百分点。confidence 的 9,996 个可比值平均绝对差 0.000328，最大 0.025。true_probability 的 10,000 个可比值平均绝对差 0.000255，最大 0.0245。
  910B 前向均值 3.410 ms/图。A100 归档前向均值 10.044 ms/图。两端计时方式及卡上负载可能不同。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
