# tonyassi--vogue-fashion-collection-15 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:1`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_model.py、timing.py、models.json。验证五个冻结 Parquet 的 SHA-256，保留 1,677 类模型头和 87,547 张同源训练集样本。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。
- inference/output_format/classification_inventory.json 改为读取 910B 本地冻结索引和数据路径。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00000-of-00005.parquet`
  - `/data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00001-of-00005.parquet`
  - `/data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00002-of-00005.parquet`
  - `/data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00003-of-00005.parquet`
  - `/data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00004-of-00005.parquet`
  - `/data/lijianxu/classification/gaoyonghan/models/tonyassi--vogue-fashion-collection-15/inference/native/indices/172.jsonl`

- 评测资格 `original_protocol_incomplete`，published train (87547 images, not independent test)。

- 数据或索引 /data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00000-of-00005.parquet
- 数据或索引 /data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00001-of-00005.parquet
- 数据或索引 /data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00002-of-00005.parquet
- 数据或索引 /data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00003-of-00005.parquet
- 数据或索引 /data/lijianxu/dataset/datasets_171_200/vogue_runway/raw/data/train-00004-of-00005.parquet
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/tonyassi--vogue-fashion-collection-15/inference/native/indices/172.jsonl
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/tonyassi--vogue-fashion-collection-15/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/tonyassi--vogue-fashion-collection-15/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m172](result/run_smoke/m172/smoke/m172/standardized_classification) | 10 | 10 | 100.0000% | 100.0000% | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m172](result/run_910b_001/m172/full/m172/standardized_classification) | 87,547 | 87,547 | 97.3626% | 99.9406% | 97.9193% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:1，npu-e07。统一评测口径标记为 original_protocol_incomplete。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。10 个同一预测类别的置信度的平均绝对差 0.000358652，最大 0.00211483。10 个真实类别概率的平均绝对差 0.000358652，最大 0.00211483。
- 全量共 87,547 张。Top-1 预测一致 87,533/87,547。910B Top-1 97.3626%，A100 97.3614%，差 +0.0011 个百分点。Top-5 为 910B 99.9406%、A100 99.9395%。前 5 名排序一致 83,986/87,547。87,533 个同一预测类别的置信度的平均绝对差 8.84439e-05，最大 0.0140513。87,547 个真实类别概率的平均绝对差 8.66318e-05，最大 0.0140513。
- 910B 同步前向 316.491 秒（3.615 ms/图），A100 前向 704.166 秒（8.043 ms/图）。
- 910B 原生计时 883.452 秒，A100 原生计时 1366.060 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
