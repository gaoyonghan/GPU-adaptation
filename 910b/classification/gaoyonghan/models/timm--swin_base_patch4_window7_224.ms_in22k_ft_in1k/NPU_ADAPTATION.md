# timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

- 模型 `timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k`，清单第 57 个。
- 环境 `npu-e07`，CANN 8.5.0，Python 3.11.16，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post2。
- 数据 `/data/lijianxu/dataset/imagenet1k_val`（val/、index.json 和 index.directory.json）。

## 实际修改的文件

- `inference/native/run_model.py` 接受单个 `npu:x` 和现有精度参数。
- `inference/native/engine.py` 校验 NPU 设备，使用 NPU autocast、同步与显存统计。计时使用 `perf_counter`，包含张量搬运、同步前向和 Top-k 处理。旧结果的计时标签仍为 `CUDA events`，对应数值按实际 NPU 计时区间解释。
- 使用已解压的 ImageNet 验证图和冻结目录索引。全量 50,000 张预测完成后补导出和评分。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/imagenet1k_val/val`
  - `/data/lijianxu/dataset/imagenet1k_val/index.json`
  - `/data/lijianxu/dataset/imagenet1k_val/index.directory.json`

- 评测资格 `public_replacement`，dataset/imagenet1k_val · ImageFolder(1000 classes × 50), 官方 ILSVRC2012 val 同批图。

## 验证结果

**冒烟** [run_smoke_010](result/run_smoke_010) · [inference_output.json](result/run_smoke_010/inference_output.json) · [evaluation_summary.json](result/run_smoke_010/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke_010](result/run_smoke_010/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_044](result/run_910b_044) · [inference_output.json](result/run_910b_044/inference_output.json) · [evaluation_summary.json](result/run_910b_044/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_044](result/run_910b_044/standardized_classification) | 50,000 | 50,000 | 85.2340% | 97.5560% | 85.0718% |

### 已记录的固定输入、指标和性能对比

- 独立冒烟 `result/run_smoke_010`，10 张，设备 `npu:2`，Top-1 100.00%、Top-5 100.00%。
- 全量 `result/run_910b_044`，50,000 张，状态、预测、评分包和 `evaluation_summary.json` 齐全。运行设备 `npu:0`。
- 冒烟和全量均使用 `/data/lijianxu/classification/evaluate.py`。全量逐样本 ID、标签与顺序已和 A100 目录下的基线比对，记录一致。

- A100 历史基线目录名 `run_001`。

| 分支 | 指标 | 基线 | 910B | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 默认 | Top-1 | 85.236% | 85.234% | -0.002 |
| 默认 | Top-5 | 97.540% | 97.556% | +0.016 |
| 默认 | Macro-F1 | 85.073% | 85.072% | -0.001 |


固定输入取双方全量同序的前 10 个样本。
- 默认分支，`n01440764/ILSVRC2012_val_00000293.JPEG` 至 `n01440764/ILSVRC2012_val_00009396.JPEG`。Top-1 一致 10/10，已导出排序一致 10/10。同一类别的已保存 logits 最大绝对差 0.0625。
- 记录的前向段，基线按 CUDA 事件，910B 按含搬运、同步和 Top-k 的墙钟，基线 1218.19 图/秒，910B 520.20 图/秒。Batch 分别为 64 和 32。
- 运行记录墙钟分别为 246.16 秒和 4339.91 秒，包含实际输入及结果记录开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
