# microsoft--beit-large-patch16-224-pt22k-ft22k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_model.py` 和 `timing.py` 保留发布者的 Transformers 前向，使用 NPU 同步、峰值显存与独立冒烟状态校验。
- `inference/native/models.json` 和 `inference/output_format/classification_inventory.json` 使用本地索引、权重及类别映射。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_191/val`
  - `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_191/config.corrected_labels.json`
  - `/data/lijianxu/classification/gaoyonghan/models/microsoft--beit-large-patch16-224-pt22k-ft22k/inference/native/indices/191.jsonl`

- 评测资格 `public_replacement`，ImageNet-1K val overlap 999 classes。

- 评测数据 `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_191/val`
- 评测数据 `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_191/config.corrected_labels.json`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/microsoft--beit-large-patch16-224-pt22k-ft22k/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/microsoft--beit-large-patch16-224-pt22k-ft22k/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m191](result/run_smoke/m191/smoke/m191/standardized_classification) | 10 | 10 | 60.0000% | 70.0000% | 60.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m191](result/run_910b_001/m191/full/m191/standardized_classification) | 49,950 | 49,950 | 53.4875% | 82.2943% | 63.8979% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910Bx4_hld`，设备 `npu:1`，环境 `npu-e07`。沿用 ImageNet-1K 交集 999 类和冻结索引，共 49,950 张。保留 21,841 类输出头和已校验的标签配置。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。完整保留排序一致 8/10。910B Top-1 60.0000%，A100 60.0000%，差 +0.0000 个百分点。Top-5 为 910B 70.0000%、A100 70.0000%。同类预测的置信度中 10 个可比值的平均绝对差 0.00460465，最大 0.0125479。真实类别概率中 10 个可比值的平均绝对差 0.00190547，最大 0.00778753。
- 全量 49,950 张。Top-1 预测一致 49,646/49,950。完整保留排序一致 45,087/49,950。910B Top-1 53.4875%，A100 53.5776%，差 -0.0901 个百分点。Top-5 为 910B 82.2943%、A100 82.3463%。同类预测的置信度中 49,646 个可比值的平均绝对差 0.00319966，最大 0.0639561。真实类别概率中 49,950 个可比值的平均绝对差 0.00206083，最大 0.0639561。
- 910B 同步前向 1045.079 秒（20.923 ms/图），A100 归档前向 1820.294 秒（36.442 ms/图）。
- 原生计时记录的整段耗时为 910B 1423.194 秒，A100 4004.983 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
