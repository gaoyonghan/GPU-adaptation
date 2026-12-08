# glazzova--body_type NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_proxy_174.py` 将原 CPU 推理换到指定 NPU，保持指标在 CPU 计算，并校验独立冒烟的协议及预测。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/classification/gaoyonghan/models/glazzova--body_type/resources/runtime/project/datasets/proxy174/index.jsonl`
  - `/data/lijianxu/classification/gaoyonghan/models/glazzova--body_type/resources/runtime/project/datasets/proxy174/images`

- 评测资格 `selected_proxy_scope`，36-image 3-class proxy，public_replacement。

- 评测数据 `/data/lijianxu/classification/gaoyonghan/models/glazzova--body_type/resources/runtime/project/datasets/proxy174`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/glazzova--body_type/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/glazzova--body_type/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [smoke](result/run_smoke/m174/smoke/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [full](result/run_910b_001/m174/full/standardized_classification) | 36 | 36 | 36.1111% | —（not_applicable_fewer_than_five_classes） | 23.3666% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:3` 和 `npu-e07`。原历史基准在 A100 容器中用 CPU 推理。910B 使用同一 FP32 权重和四类输出，评测使用逐图查验 SHA-256 的 36 张三类代理集。hulk 无真实样本，其预测计为错误。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。各类别概率的 40 个可比值，平均绝对差 2.42516e-07，最大 1.90735e-06。
- 全量 36 张。Top-1 预测与历史参照一致 36/36，排序一致 36/36。Top-1 36.1111%，历史参照 36.1111%，差 +0.0000 个百分点。各类别概率的 144 个可比值，平均绝对差 1.71156e-07，最大 1.90735e-06。
- 910B 同步前向 0.048 秒，平均 1.324 ms/图。历史参照前向 1.368 秒，平均 37.995 ms/图。原运行器记录耗时为 910B 0.544 秒、历史参照 1.859 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
