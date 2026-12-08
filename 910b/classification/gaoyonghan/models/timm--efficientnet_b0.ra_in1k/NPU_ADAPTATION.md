# timm--efficientnet_b0.ra_in1k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_model.py、models.json、.runtime/timm/validate.py。改读已有解压 ImageNet 和冻结索引，核对 50,000 张图像的标签及 CRC32。保留 timm 1.0.15 的权重、变换、批大小和原 Top-1/Top-5 评分。删除 CUDA、APEX 和多卡执行分支。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/index.json`
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`

- 评测资格 `original_exact`。

- 数据或索引 /data/lijianxu/dataset/prepared/imagenet1k_val/index.json
- 数据或索引 /data/lijianxu/dataset/prepared/imagenet1k_val/val
- 数据或索引 /data/lijianxu/dataset/ImageNet/LOC_val_solution.csv
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/timm--efficientnet_b0.ra_in1k/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/timm--efficientnet_b0.ra_in1k/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m87-efficientnet_b0.ra_in1k](result/run_smoke/m087/m87-efficientnet_b0.ra_in1k/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 90.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m87-efficientnet_b0.ra_in1k](result/run_910b_001/m087/m87-efficientnet_b0.ra_in1k/standardized_classification) | 50,000 | 50,000 | 77.6980% | 93.5240% | 77.4274% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:3，npu-e07。统一评测口径标记为 original_exact。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 90.0000%，A100 90.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。
- 全量共 50,000 张。Top-1 预测一致 49,986/50,000。910B Top-1 77.6980%，A100 77.6900%，差 +0.0080 个百分点。Top-5 为 910B 93.5240%、A100 93.5300%。前 5 名排序一致 49,393/50,000。
- 910B 同步前向 48.160 秒（0.963 ms/图），A100 前向 56.292 秒（1.126 ms/图）。
- A100 前向取自 SenseTime_A100_Jump 的 m087/timing/full/calls-362492.jsonl，计入 6,250 次模型前向。
- 910B 原生计时 348.001 秒，A100 原生计时 1334.237 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
