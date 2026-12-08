# timm--tf_efficientnetv2_s.in21k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e24`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

m199 · `timm--tf_efficientnetv2_s.in21k`，单卡容器 `SenseTime_910B`，设备 `npu:0`。环境为 `npu-e24`，使用 Python 3.11.16、CANN 8.5.0、torch 2.7.1+cpu、torch-npu 2.7.1.post2 和 torchvision 0.22.1+cpu。

## 实际修改的文件

- `inference.py`、`inference/entrypoint.json`、`inference/environment.json` 使用 NPU 单卡入口。继承 CANN 的 Python 搜索路径，并检查冒烟与全量结果目录独立。
- `inference/native/run_model.py` 使用 NPU 执行和设备检查。保留模型原预处理、后处理、CPU 指标和预测格式，前向使用 FP32。在校验原始 `validate.py` 后于内存替换 CUDA 设备和多卡分支，保留权重、分类头、排序和验证循环。
- `inference/native/timing.py` 使用 NPU 同步与 `perf_counter` 记录前向耗时。
- `inference/native/setup_env.sh` 初始化 CANN，激活已有 `npu-e24`。`requirements.txt` 使用该模型的 NPU 依赖。
- `inference/native/models.json`、`inference/output_format/classification_inventory.json` 使用 910B 的模型资源、冻结索引和类别映射路径。冻结索引 `inference/native/indices/199.jsonl` 共 49,950 条。按索引读取 `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_199/val` 下已解压的验证图片。该模型的 487 个冻结 timm 源文件均通过 SHA-256 校验。保留 IN22K 分类头，只评测 ImageNet-1K 与原输出类别重合的 999 类。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_199/val`
  - `/data/lijianxu/dataset/datasets_171_200/imagenet_overlap_199/native_class_map.txt`
  - `/data/lijianxu/classification/gaoyonghan/models/timm--tf_efficientnetv2_s.in21k/inference/native/indices/199.jsonl`

- 评测资格 `public_replacement`，ImageNet-1K val overlap 999 classes。

- 两个目录均保留 `inference_output.json`、`evaluation_summary.json`、原生预测、计时、状态和统一评测结果。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m199](result/run_smoke/m199/smoke/m199/standardized_classification) | 10 | 10 | 70.0000% | 90.0000% | 70.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m199](result/run_910b_001/m199/full/m199/standardized_classification) | 49,950 | 49,950 | 52.7147% | 80.7067% | 62.5459% |

### 已记录的固定输入、指标和性能对比

- 固定 10 张样本通过 NPU 推理及 `/data/lijianxu/classification/evaluate.py` 冒烟评测。Top-1 70.00%，Top-5 90.00%。按样本 ID 对齐 A100 归档，10/10 条预测匹配，标签一致 10 条。Top-1 一致 10/10（100.0000%），Top-5 顺序一致 10/10（100.0000%），Top-5 类别集合一致 10/10（100.0000%）。A100 归档未保存可比置信度。
- 全量推理与统一评测完成，49,950 张。910B Top-1 52.7147%，Top-5 80.7067%。按同一批样本重算的 A100 Top-1 52.7127%，Top-5 80.7027%。变化 +0.0020、+0.0040 个百分点。按样本 ID 对齐 A100 归档，49,950/49,950 条预测匹配，标签一致 49,950 条。Top-1 一致 49,903/49,950（99.9059%），Top-5 顺序一致 49,239/49,950（98.5766%），Top-5 类别集合一致 49,712/49,950（99.5235%）。A100 归档未保存可比置信度。
- 全量前向均值为 910B 11.399 ms/图，A100 15.566 ms/图。910B 由 NPU 同步配合 `perf_counter` 计时，A100 使用 CUDA event，两种口径和运行条件可能影响直接比较。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
