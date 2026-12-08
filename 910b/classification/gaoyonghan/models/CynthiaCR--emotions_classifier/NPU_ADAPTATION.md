# CynthiaCR--emotions_classifier NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。

加载已转换的本地 PyTorch 权重

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py，加入 npu:x 设备和独立输出目录，全量校验冒烟状态，权重核验报告写入结果目录。
- 修改 inference/native.py，将前向、显存统计和同步计时改为 NPU。保留原 NumPy 预处理、种子 42 的固定分层抽样、CPU 排序和统一评测。
- 本轮复用经过 SHA-256 核验的 TensorFlow 转 PyTorch 权重。归档转换检查的最大 logit 绝对差为 3.34e-6，检查范围为 3 张。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/Visual_Emotional_Analysis/Dataset`

- 评测资格 `fixed_local_subset_training_overlap_unknown`，FastJobs/Visual_Emotional_Analysis，fixed_stratified_160_of_800。

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/CynthiaCR--emotions_classifier/result/run_smoke
- 全量 /data/lijianxu/classification/gaoyonghan/models/CynthiaCR--emotions_classifier/result/run_910b_001

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_smoke](result/run_smoke/score_classification) | 10 | 10 | 0.0000% | 100.0000% | 0.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [run_910b_001](result/run_910b_001/score_classification) | 160 | 160 | 40.6250% | 100.0000% | 31.6700% |

### 已记录的固定输入、指标和性能对比

- 冒烟 10 张，Top-1 0.0000%，Top-5 100.0000%。全量 160 张，Top-1 40.6250%，Top-5 100.0000%。
  无可用于按样本对齐的已完成 A100 预测。冒烟与本次全量中同一批样本的对比如下。
  按样本 ID 对齐 本轮全量 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。按类别对齐的 80 个分数平均绝对差 1.83e-07，最大 1.31e-06。
  910B 前向均值 1.495 ms/图。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
