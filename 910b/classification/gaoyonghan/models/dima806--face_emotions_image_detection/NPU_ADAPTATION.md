# dima806--face_emotions_image_detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。 权重校验记录写入对应结果目录。
- `inference/native.py` 使用单张 NPU 执行 ViT 前向，分别记录同步前向和原生端到端耗时。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/face_emotions_image_detection/extracted`
  - `/data/lijianxu/dataset/datasets_171_200/oahega/dataset.zip`

- 评测资格 `independent_local_evaluation`，Local face emotion images (OAHEGA candidate)，all_local_images。

- 评测数据 `/data/lijianxu/dataset/face_emotions_image_detection/extracted`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/dima806--face_emotions_image_detection/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/dima806--face_emotions_image_detection/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `run_004`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/score_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/score_classification) | 15,453 | 15,453 | 75.7264% | 99.9223% | 76.0564% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:3` 和 `npu-e07`。使用 910B 已解压的 OAHEGA v2，共 15,453 张。保留原 torchvision 变换、CPU logits 稳定排序、分类报告和混淆矩阵。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。Top-5 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。按类别 ID 对齐的 logits的 60 个可比值，平均绝对差 0.00209646，最大 0.00997129。
- 全量 15,453 张。Top-1 预测与历史参照一致 15,405/15,453，排序一致 15,175/15,453。Top-1 75.7264%，历史参照 75.8041%，差 -0.0777 个百分点。Top-5 99.9223%，历史参照 99.9223%，差 +0.0000 个百分点。按类别 ID 对齐的 logits的 92,718 个可比值，平均绝对差 0.00286631，最大 0.0491852。
- 910B 同步前向 14.179 秒，平均 0.918 ms/图。历史参照缺少独立前向计时。原运行器记录耗时为 910B 121.972 秒、历史参照 592.417 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
