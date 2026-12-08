# Diginsa--Plant-Disease-Detection-Project NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py 和 inference/entrypoint.json，选择单个 npu:x，分开保存冒烟和全量结果。
- 修改 inference/native/run_model.py、inference/native/models.json、inference/environment.json 和 requirements.txt，替换 CUDA 初始化、同步和依赖。保留原 FP32 前向、图像预处理和评测。
- 复用 PlantVillage color_test、原 ZIP 和冻结索引，沿用原标签映射。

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

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/Diginsa--Plant-Disease-Detection-Project/result/run_smoke
- 全量 /data/lijianxu/classification/gaoyonghan/models/Diginsa--Plant-Disease-Detection-Project/result/run_910b_001
- A100 历史基线目录名 `full_repair_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m71-Plant-Disease-Detection-Project](result/run_smoke/m071/m71-Plant-Disease-Detection-Project/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m71-Plant-Disease-Detection-Project](result/run_910b_001/m071/m71-Plant-Disease-Detection-Project/standardized_classification) | 10,709 | 10,709 | 97.7309% | 99.9720% | 96.8613% |

### 已记录的固定输入、指标和性能对比

- 冒烟 10 张，Top-1 100.0000%，Top-5 100.0000%。全量 10,709 张，Top-1 97.7309%，Top-5 99.9720%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 9/10（90.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,709 条标签一致，Top-1 预测一致 10,707/10,709（99.9813%）。Top-5 排序一致 10,307/10,709（96.2461%）。A100 Top-1 97.7309%，Top-5 99.9720%。指标变化 Top-1 +0.0000、Top-5 +0.0000 个百分点。
  910B 前向均值 2.424 ms/图。A100 归档无独立前向耗时。运行器记录的总耗时为 910B 75.37 秒、A100 129.25 秒，包含数据准备和评测开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
