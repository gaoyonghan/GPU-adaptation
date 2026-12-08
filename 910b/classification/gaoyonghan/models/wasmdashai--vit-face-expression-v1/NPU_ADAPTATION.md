# wasmdashai--vit-face-expression-v1 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_m75_fer2013.py、run_m75_fer2013.sh。保留批大小 16、原 FER2013 标签映射及 CPU 准确率评分。使用已存在的 deadskull7 CSV 的 PrivateTest 3,589 张。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/fer2013/deadskull7/fer2013.csv`

- 评测资格 `public_replacement_author_test_unverified`，PrivateTest。

- 数据或索引 /data/lijianxu/dataset/fer2013/deadskull7/fer2013.csv
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/wasmdashai--vit-face-expression-v1/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/wasmdashai--vit-face-expression-v1/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_20261205_170922_997179](result/run_smoke/m075/smoke/run_20261205_170922_997179/standardized_classification) | 10 | 10 | 70.0000% | —（unavailable_native_output_missing_top5） | 53.1746% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_20261205_171018_233859](result/run_910b_001/m075/full/run_20261205_171018_233859/standardized_classification) | 3,589 | 3,589 | 71.8027% | —（unavailable_native_output_missing_top5） | 71.1100% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910B 的 npu:0，npu-e07。统一评测口径标记为 public_replacement_author_test_unverified。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 70.0000%，A100 70.0000%，差 +0.0000 个百分点。
- 全量共 3,589 张。Top-1 预测一致 3,587/3,589。910B Top-1 71.8027%，A100 71.8027%，差 +0.0000 个百分点。
- 910B 同步前向 9.920 秒（2.764 ms/图），A100 前向 14.094 秒（3.927 ms/图）。
- A100 前向取自 SenseTime_A100_Jump 的 m075/timing/full/process-366999.json，计入 225 次模型前向。
- 910B 原生计时 18.096 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
