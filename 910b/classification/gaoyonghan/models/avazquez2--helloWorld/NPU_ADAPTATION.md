# avazquez2--helloWorld NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 和 `inference/native/timing.py` 保留本模型的 Transformers 前向，改用 NPU 同步和显存统计，并在全量阶段核对独立冒烟状态。
- `inference/native/models.json` 与 `inference/output_format/classification_inventory.json` 固定 910B 本地索引和评测路径。使用归档时按文件内容校验。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/cats_dogs_redux/raw/dogs-vs-cats-redux-kernels-edition.zip`
  - `/data/lijianxu/classification/gaoyonghan/models/avazquez2--helloWorld/inference/native/indices/176.jsonl`

- 评测资格 `public_replacement`，labelled competition train; test ground truth unavailable。

- 评测数据 `/data/lijianxu/dataset/datasets_171_200/cats_dogs_redux/raw/dogs-vs-cats-redux-kernels-edition.zip`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/avazquez2--helloWorld/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/avazquez2--helloWorld/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m176](result/run_smoke/m176/smoke/m176/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m176](result/run_910b_001/m176/full/m176/standardized_classification) | 25,000 | 25,000 | 98.6000% | —（not_applicable_fewer_than_five_classes） | 98.6000% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:2` 和 `npu-e07`。保持 Cats vs Dogs Redux 冻结的 25,000 张图及原嵌套 ZIP 读取方式。全选集成员 CRC32 核对通过，ZIP 的 SHA-256 与 A100 盘点一致。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。预测置信度（仅同一预测类别）的 10 个可比值，平均绝对差 0.000132287，最大 0.000700593。真类概率的 10 个可比值，平均绝对差 0.000132287，最大 0.000700593。正类概率的 10 个可比值，平均绝对差 0.000132264，最大 0.000700586。
- 全量 25,000 张。Top-1 预测与历史参照一致 24,998/25,000，排序一致 24,998/25,000。Top-1 98.6000%，历史参照 98.5920%，差 +0.0080 个百分点。预测置信度（仅同一预测类别）的 24,998 个可比值，平均绝对差 0.000264811，最大 0.00668168。真类概率的 25,000 个可比值，平均绝对差 0.000264901，最大 0.00668168。正类概率的 25,000 个可比值，平均绝对差 0.000264901，最大 0.00668168。
- 910B 同步前向 86.562 秒，平均 3.462 ms/图。历史参照前向 216.948 秒，平均 8.678 ms/图。原运行器记录耗时为 910B 170.190 秒、历史参照 307.854 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
