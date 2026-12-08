# SanketJadhav--PlantDiseaseClassifier-Resnet50 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 与 `inference/native/models.json` 保留此模型的 Transformers 前向，移出通用运行器中本模型用不到的 timm 与其它模型执行分支。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/plantvillage_eval/data.zip`
  - `/data/lijianxu/dataset/plantvillage_eval/splits/color_test.txt`
  - `/data/lijianxu/dataset/prepared/plantvillage_index/index.json`

- 评测资格 `public_replacement`。

- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/SanketJadhav--PlantDiseaseClassifier-Resnet50/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/SanketJadhav--PlantDiseaseClassifier-Resnet50/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_repair_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m89-PlantDiseaseClassifier-Resnet50](result/run_smoke/m089/m89-PlantDiseaseClassifier-Resnet50/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m89-PlantDiseaseClassifier-Resnet50](result/run_910b_001/m089/m89-PlantDiseaseClassifier-Resnet50/standardized_classification) | 10,709 | 10,709 | 93.3047% | 99.7852% | 92.4341% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:0 和 npu-e07。使用 PlantVillage 冻结索引、ZIP 和 38 类映射。沿用原 Transformers 处理器、Top-5 导出与 CPU 指标。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 9/10。Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。Top-5 100.0000%，A100 100.0000%，差 +0.0000 个百分点。
- 全量 10,709 张。Top-1 预测与 A100 一致 10,699/10,709，排序一致 10,318/10,709。Top-1 93.3047%，A100 93.2113%，差 +0.0934 个百分点。Top-5 99.7852%，A100 99.7852%，差 +0.0000 个百分点。
- 原 A100 归档提供类别排序，数值对照使用 Top-1 及 Top-5。
- 910B 同步前向 12.791 秒，平均 1.194 ms/图。A100 归档缺少独立前向计时。原运行器记录耗时为 910B 60.155 秒、A100 131.085 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
