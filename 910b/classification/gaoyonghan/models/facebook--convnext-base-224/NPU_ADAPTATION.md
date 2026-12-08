# facebook--convnext-base-224 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 和 `inference/native/models.json` 保留本模型的 NPU Transformers 前向，记录同步耗时和显存。按阶段核验解压图像的 CRC32。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/index.json`
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`

- 评测资格 `original_exact`。

- 评测数据 `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/facebook--convnext-base-224/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/facebook--convnext-base-224/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m84-convnext-base-224](result/run_smoke/m084/m84-convnext-base-224/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 80.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m84-convnext-base-224](result/run_910b_001/m084/m84-convnext-base-224/standardized_classification) | 50,000 | 50,000 | 83.8360% | 96.7460% | 83.6361% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:1` 和 `npu-e07`。使用已有的 ImageNet-1K 解压验证目录及冻结索引。保持原 50,000 张和标签，按冒烟或全量范围检查 CRC32。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 80.0000%，历史参照 80.0000%，差 +0.0000 个百分点。Top-5 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。
- 全量 50,000 张。Top-1 预测与历史参照一致 49,971/50,000，排序一致 48,607/50,000。Top-1 83.8360%，历史参照 83.8380%，差 -0.0020 个百分点。Top-5 96.7460%，历史参照 96.7460%，差 +0.0000 个百分点。
- 历史参照提供类别排序，数值对照使用 Top-1 及 Top-5。
- 910B 同步前向 138.238 秒，平均 2.765 ms/图。历史参照缺少独立前向计时。原运行器记录耗时为 910B 652.226 秒、历史参照 3767.127 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
