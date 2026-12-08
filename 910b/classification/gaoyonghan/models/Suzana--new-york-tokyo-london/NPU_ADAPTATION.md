# Suzana--new-york-tokyo-london NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 与 `inference/native/timing.py` 保留此模型的 Transformers 前向，使用 NPU 同步和前向计时，校验独立冒烟的协议指纹。
- `inference/output_format/classification_inventory.json` 改用 910B 冻结清单和索引路径。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/streetscapes/images`
  - `/data/lijianxu/classification/gaoyonghan/models/Suzana--new-york-tokyo-london/inference/native/indices/187.jsonl`

- 评测资格 `public_replacement`，accepted KartaView 1376, London/New York/Tokyo。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/Suzana--new-york-tokyo-london/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/Suzana--new-york-tokyo-london/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m187](result/run_smoke_002/m187/smoke/m187/standardized_classification) | 10 | 10 | 70.0000% | —（not_applicable_fewer_than_five_classes） | 55.2381% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m187](result/run_910b_001/m187/full/m187/standardized_classification) | 1,376 | 1,376 | 61.2645% | —（not_applicable_fewer_than_five_classes） | 58.0988% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:2 和 npu-e07。保留三类标签、街景冻结索引、原预处理及后处理。同步计时前后固定输入预测通过原运行器自检。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 70.0000%，A100 70.0000%，差 +0.0000 个百分点。预测置信度的 10 个可比值，平均绝对差 0.00135671，最大 0.00362819。真类概率的 10 个可比值，平均绝对差 0.00110517，最大 0.00362819。
- 全量 1,376 张。Top-1 预测与 A100 一致 1,372/1,376，排序一致 1,370/1,376。Top-1 61.2645%，A100 61.3372%，差 -0.0727 个百分点。预测置信度的 1,372 个可比值，平均绝对差 0.00134282，最大 0.0087052。真类概率的 1,376 个可比值，平均绝对差 0.00114173，最大 0.0087052。
- 910B 同步前向 5.256 秒，平均 3.819 ms/图。A100 归档前向 11.820 秒，平均 8.590 ms/图。原运行器记录耗时为 910B 135.530 秒、A100 1172.159 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
