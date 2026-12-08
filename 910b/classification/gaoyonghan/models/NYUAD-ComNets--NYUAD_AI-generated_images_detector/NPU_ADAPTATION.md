# NYUAD-ComNets--NYUAD_AI-generated_images_detector NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 与 `inference/native/models.json` 改用 NPU pipeline、NPU 显存统计及同步前向计时。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/synthbuster_eval/synthbuster.zip`
  - `/data/lijianxu/dataset/raise_tiff_x300_kaggle/raise_tiff_x300_kaggle.zip`

- 评测资格 `existing_protocol_not_officially_verified`。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/NYUAD-ComNets--NYUAD_AI-generated_images_detector/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/NYUAD-ComNets--NYUAD_AI-generated_images_detector/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_repair_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m072](result/run_smoke_002/m072/standardized_classification) | 10 | 10 | 90.0000% | —（not_applicable_fewer_than_five_classes） | 89.6296% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m072](result/run_910b_001/m072/standardized_classification) | 900 | 900 | 81.3333% | —（not_applicable_fewer_than_five_classes） | 80.6801% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:0 和 npu-e07。保持作者 ViT、FP32、eager attention、RGB 和三类概率输出。冻结选择为每类 300 张，共 900 张。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 90.0000%，A100 90.0000%，差 +0.0000 个百分点。类别概率的 30 个可比值，平均绝对差 0.000587324，最大 0.00631675。
- 全量 900 张。Top-1 预测与 A100 一致 899/900，排序一致 899/900。Top-1 81.3333%，A100 81.3333%，差 +0.0000 个百分点。类别概率的 2,700 个可比值，平均绝对差 0.000295504，最大 0.0158076。
- 910B 同步前向 7.046 秒，平均 7.829 ms/图。A100 归档缺少独立前向计时。原运行器记录耗时为 910B 220.551 秒、A100 1925.189 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
