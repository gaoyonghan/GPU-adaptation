# metadome--face_shape_classification NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 支持单张 `npu:x`，冒烟和全量分别运行并写各自的结果。
- `inference/native/run_m92_native.py` 保留 HuggingPics 的 collator 和原始 ZIP 解码，使用 NPU FP16 autocast 和 CPU 的按样本加权交叉熵、Top-1。
- `inference/native/models_m92.json`、`models_m92_native.json` 更新运行依赖和验证流程。
- `inference/native/run_m92_native.sh` 加载 CANN 和 npu-e07，并调用模型入口。
- `inference/native/run_m92.py` 保留权重和 ZIP 的核验函数并移除旧 CUDA 入口。`run_m92.sh` 转调 NPU 启动脚本。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 依赖并移除 CUDA 专用包。
- `inference/native/setup_env.sh` 激活现有 npu-e07，检查 CANN 与包版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/face_shape_test/face-shape-dataset.zip`

- 评测资格 `public_replacement`，testing_set。

- 评测数据 `/data/lijianxu/dataset/face_shape_test/face-shape-dataset.zip`
- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/metadome--face_shape_classification/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_002`](/data/lijianxu/classification/gaoyonghan/models/metadome--face_shape_classification/result/run_910b_002/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段各自保存预测、指标和状态，使用 `/data/lijianxu/classification/evaluate.py` 统一评测。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [smoke_check](result/run_smoke_002/m092/smoke/run_20261205_164706_320166/smoke_check/standardized_classification) | 10 | 10 | 40.0000% | —（unavailable_native_output_missing_top5） | 36.0000% |

**全量** [run_910b_002](result/run_910b_002) · [inference_output.json](result/run_910b_002/inference_output.json) · [evaluation_summary.json](result/run_910b_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [evaluation](result/run_910b_002/m092/full/run_20261205_164755_515838/evaluation/standardized_classification) | 1,000 | 1,000 | 52.3000% | —（unavailable_native_output_missing_top5） | 52.8391% |

### 已记录的固定输入、指标和性能对比

- 容器 `SenseTime_910B`，设备 `npu:0`，环境 `npu-e07`。沿用替代集 testing_set 1,000 张与历史固定标签。冒烟每类 2 张。
- 固定输入与冒烟 10 张。Top-1 预测一致 10/10。910B Top-1 40.0000%，A100 40.0000%，差 +0.0000 个百分点。
- 全量 1,000 张。Top-1 预测一致 1,000/1,000。910B Top-1 52.3000%，A100 52.3000%，差 +0.0000 个百分点。
- 清理共享核验脚本后，在单卡重新完成 `run_smoke_002` 和 `run_910b_002`。
- CPU 样本平均交叉熵为 910B 1.64495771，A100 Lightning 归档 1.64440835，绝对差 0.000549367。
- 归档逐样本预测提供类别排序或 Top-1。
- 910B 同步前向 11.451 秒（11.451 ms/图）。A100 归档缺少独立前向计时。
- 原生计时记录的整段耗时为 910B 23.866 秒，A100 131.181 秒。包含各自的数据读取和运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
