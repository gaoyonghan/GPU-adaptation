# gatecitypreservation--architectural_styles NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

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
  - `/data/lijianxu/dataset/datasets_171_200/architectural_styles/raw/architectural-styles-dataset.zip`
  - `/data/lijianxu/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/inference/native/indices/189.jsonl`

- 评测资格 `conditional_filtered_proxy`，three previously selected candidate styles, one archive tree，public_replacement。

- 评测数据 `/data/lijianxu/dataset/datasets_171_200/architectural_styles/raw/architectural-styles-dataset.zip`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m189](result/run_smoke/m189/smoke/m189/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 44.4444% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m189](result/run_910b_001/m189/full/m189/standardized_classification) | 1,175 | 1,175 | 76.0000% | 100.0000% | 76.9187% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:3` 和 `npu-e07`。沿用原 1,539 张图推理范围及冻结成员 CRC32。冒烟从协议可计分的类别中固定选 10 张。全量评测沿用历史限定映射，剔除 364 张无已核实映射的图。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 80.0000%，历史参照 80.0000%，差 +0.0000 个百分点。Top-5 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。预测置信度（仅同一预测类别）的 10 个可比值，平均绝对差 0.000659099，最大 0.00187653。
- 全量 1,175 张。Top-1 预测与历史参照一致 1,173/1,175，排序一致 1,170/1,175。Top-1 76.0000%，历史参照 76.1702%，差 -0.1702 个百分点。Top-5 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。预测置信度（仅同一预测类别）的 1,173 个可比值，平均绝对差 0.000581959，最大 0.00298312。
- 全量流程推理 1,539 张，其中原始 Top-1 一致 1,537 张。符合既有映射且纳入统一评测的样本为 1,175 张。
- 910B 同步前向 5.392 秒，平均 3.503 ms/图。历史参照前向 12.779 秒，平均 8.303 ms/图。原运行器记录耗时为 910B 15.406 秒、历史参照 24.749 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
