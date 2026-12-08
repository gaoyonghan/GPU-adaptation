# dima806--medicinal_plants_image_detection NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

2026-12-06 · `npu-e07` · `SenseTime_910Bx4_hld` `npu:3` · CANN 8.5.0 / Python 3.11.16 / torch 2.7.1+cpu / torch-npu 2.7.1.post2。

## 实际修改的文件

- `inference.py` 隔离结果目录和运行缓存。`inference/entrypoint.json`、`inference/native/run_model.py` 采用单张 `npu:N`，读取现有评测集并检查总张数。`inference/native/engine.py` 保留 BF16 autocast、预处理、标签映射、排名和输出格式，改用 NPU 同步及显存统计。`inference/native/model.json` 和 `inference/native/prepare_dataset.py` 移除 CUDA 自动生成评测数据流程。
- 评测输入位于 `/data/lijianxu/dataset` 下的 `indian_170/indian_170.parquet`，沿用模型目录 `inference/labels/indian_170_classmap.json`。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/indian_170`

- 评测资格 `selected_proxy_scope`，dataset/indian_170 · med.zip 中 46 个可对应类目录, 每簇 ≤80 张 (3680 images)，same_domain_sample。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/standardized_classification) | 12 | 12 | 91.6667% | 100.0000% | 91.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/standardized_classification) | 3,680 | 3,680 | 86.1685% | 89.3750% | 86.1633% |

### 已记录的固定输入、指标和性能对比

- `result/run_smoke` 完成 12 张，`result/run_910b_001` 完成 3,680 张。两次均用 `/data/lijianxu/classification/evaluate.py` 评分，并分别保存预测、指标和状态。
- 固定输入核对 两端全量结果中相同的前 12 张。冒烟由原生分片抽样逻辑选取 12 张。Parquet 中的图像字节的 SHA-256 一致，Top-1 预测一致 12/12，已记录的排名序列一致 8/12，同类别已记录分数的最大绝对差为 0.078125。
- 全量样本 ID、标签及顺序的 SHA-256 与 A100 `result/run_001` 归档一致。Top-1 为 86.1957% → 86.1685%（-0.0272 个百分点），Top-5 为 89.3750% → 89.3750%。
- A100 → 910B 模型计时为 0.5630 → 0.4400 ms/张，运行总耗时为 62.332 → 48.490 秒。910B 使用同步墙钟计时，计入传输及排名操作的部分开销。两端模型计时口径存在差异。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
