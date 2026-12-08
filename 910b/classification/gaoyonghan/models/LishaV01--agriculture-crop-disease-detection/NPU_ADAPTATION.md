# LishaV01--agriculture-crop-disease-detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py 和 inference/entrypoint.json，选择单个 npu:x，分开保存冒烟和全量结果。
- 修改 inference/native/run_model.py、inference/native/timing.py 和 inference/native/models.json，使用单 NPU 和同步前向计时，保留样本顺序、类别映射和评测。
- 修改 inference/output_format/classification_inventory.json，将转换阶段的模型和数据引用改为 910B 路径。更新 requirements.txt 和 inference/environment.json，去除 CUDA 专用依赖。
- 容器校验沿用清单的秒级时间戳、文件大小和冻结索引，并核对 ZIP 内对应条目的 CRC32 及字节数。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/fc45dhlpd/15 Crop 45 Disease and Healthy Leaf dataset.zip`
  - `/data/lijianxu/classification/gaoyonghan/models/LishaV01--agriculture-crop-disease-detection/inference/native/indices/185.jsonl`

- 评测资格 `public_replacement`，exact-name supported crop/disease classes only。

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/LishaV01--agriculture-crop-disease-detection/result/run_smoke
- 全量 /data/lijianxu/classification/gaoyonghan/models/LishaV01--agriculture-crop-disease-detection/result/run_910b_001
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m185](result/run_smoke/m185/smoke/m185/standardized_classification) | 10 | 10 | 20.0000% | 90.0000% | 22.2222% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m185](result/run_910b_001/m185/full/m185/standardized_classification) | 9,708 | 9,708 | 18.2324% | 83.0758% | 28.4930% |

### 已记录的固定输入、指标和性能对比

- 冒烟 10 张，Top-1 20.0000%，Top-5 90.0000%。全量 9,708 张，Top-1 18.2324%，Top-5 83.0758%。
  冒烟。按样本 ID 对齐 CPU 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。confidence 的 10 个可比值平均绝对差 0.00143，最大 0.00321。true_probability 的 10 个可比值平均绝对差 0.000551，最大 0.00156。
  全量。按样本 ID 对齐 CPU 归档，9,708 条标签一致，Top-1 预测一致 9,678/9,708（99.6910%）。Top-5 排序一致 9,446/9,708（97.3012%）。CPU Top-1 18.1809%，Top-5 83.1170%。指标变化 Top-1 +0.0515、Top-5 -0.0412 个百分点。confidence 的 9,678 个可比值平均绝对差 0.00259，最大 0.0293。true_probability 的 9,708 个可比值平均绝对差 0.000897，最大 0.0265。
  910B 前向均值 0.492 ms/图。没有可用于 A100 性能比较的归档。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
