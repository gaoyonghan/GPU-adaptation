# osanseviero--llama-alpaca-guanaco-vicuna NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_model.py、timing.py、models.json。保留原 ViT 图像处理器、四类映射和 800 条 Llamastics 代理样本，沿用历史重复样本处理。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。
- inference/output_format/classification_inventory.json 改为读取 910B 本地冻结索引和数据路径。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/datasets_171_200/llamastics/images`
  - `/data/lijianxu/classification/gaoyonghan/models/osanseviero--llama-alpaca-guanaco-vicuna/inference/native/indices/192.jsonl`

- 评测资格 `public_replacement`，accepted external reference set。

- 数据或索引 /data/lijianxu/dataset/datasets_171_200/llamastics/images
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/osanseviero--llama-alpaca-guanaco-vicuna/inference/native/indices/192.jsonl
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/osanseviero--llama-alpaca-guanaco-vicuna/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/osanseviero--llama-alpaca-guanaco-vicuna/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m192](result/run_smoke/m192/smoke/m192/standardized_classification) | 10 | 10 | 40.0000% | —（not_applicable_fewer_than_five_classes） | 62.5000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m192](result/run_910b_001/m192/full/m192/standardized_classification) | 800 | 800 | 52.7500% | —（not_applicable_fewer_than_five_classes） | 45.8490% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:0，npu-e07。统一评测口径标记为 public_replacement。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 40.0000%，A100 40.0000%，差 +0.0000 个百分点。10 个同一预测类别的置信度的平均绝对差 0.000515705，最大 0.0017468。10 个真实类别概率的平均绝对差 0.000416021，最大 0.00101408。
- 全量共 800 张。Top-1 预测一致 799/800。910B Top-1 52.7500%，A100 52.8750%，差 -0.1250 个百分点。前 4 名排序一致 797/800。799 个同一预测类别的置信度的平均绝对差 0.000431428，最大 0.00228882。800 个真实类别概率的平均绝对差 0.000374775，最大 0.0018996。
- 910B 同步前向 2.805 秒（3.507 ms/图），A100 前向 6.849 秒（8.561 ms/图）。
- 910B 原生计时 13.733 秒，A100 原生计时 26.955 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
