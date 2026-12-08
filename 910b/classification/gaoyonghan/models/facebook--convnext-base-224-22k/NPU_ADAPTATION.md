# facebook--convnext-base-224-22k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/eval_imagenet1k_to_22k.py` 只在指定 NPU 执行，使用同步前向计时，保留两套候选范围和排名。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
  - `/data/lijianxu/classification/gaoyonghan/models/facebook--convnext-base-224-22k/resources/runtime/assets/labels/imagenet22k_synsets.txt`

- 评测资格 `selected_proxy_scope`。

- 评测数据 `/data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/facebook--convnext-base-224-22k/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/facebook--convnext-base-224-22k/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m100](result/run_smoke/m100/standardized_classification) | 10 | 10 | 40.0000% | 90.0000% | 54.1667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m100](result/run_910b_001/m100/standardized_classification) | 4,995 | 4,995 | 57.3974% | 84.9650% | 65.0242% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:2` 和 `npu-e07`。读取已有的 ImageNet 验证目录和标签 CSV，沿用每个可映射类最多 5 张的归档协议。保留完整 22K 输出头和限制到可映射类别的两组指标。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 9/10。Top-1 40.0000%，历史参照 40.0000%，差 +0.0000 个百分点。Top-5 90.0000%，历史参照 90.0000%，差 +0.0000 个百分点。
- 全量 4,995 张。Top-1 预测与历史参照一致 4,989/4,995，排序一致 4,782/4,995。Top-1 57.3974%，历史参照 57.3774%，差 +0.0200 个百分点。Top-5 84.9650%，历史参照 84.9850%，差 -0.0200 个百分点。
- ImageNet-1K 限定类别空间 Top-1 83.7437%，对照 83.7638%。Top-5 97.0971%，对照 97.1171%。
- 历史参照提供类别排序，数值对照使用 Top-1 及 Top-5。
- 910B 同步前向 18.566 秒，平均 3.717 ms/图。历史参照前向 21.886 秒，平均 4.382 ms/图。原运行器记录耗时为 910B 60.495 秒、历史参照 175.471 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
