# microsoft--swinv2-large-patch4-window12-192-22k NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/eval_imagenet1k_to_22k.py。保留 22K 分类头和原 999 类映射。沿用每类最多 5 张的固定协议，保留全分类头与受限类别两种排名。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val`
  - `/data/lijianxu/dataset/ImageNet/LOC_val_solution.csv`
  - `/data/lijianxu/classification/gaoyonghan/models/microsoft--swinv2-large-patch4-window12-192-22k/resources/runtime/assets/labels/imagenet22k_synsets.txt`

- 评测资格 `selected_proxy_scope`。

- 数据或索引 /data/lijianxu/dataset/ImageNet/ILSVRC/Data/CLS-LOC/val
- 数据或索引 /data/lijianxu/dataset/ImageNet/LOC_val_solution.csv
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/microsoft--swinv2-large-patch4-window12-192-22k/resources/runtime/assets/labels/imagenet22k_synsets.txt
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/microsoft--swinv2-large-patch4-window12-192-22k/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/microsoft--swinv2-large-patch4-window12-192-22k/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m086](result/run_smoke/m086/standardized_classification) | 10 | 10 | 50.0000% | 100.0000% | 66.0714% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m086](result/run_910b_001/m086/standardized_classification) | 4,995 | 4,995 | 42.0420% | 64.1842% | 47.4024% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:3，npu-e07。统一评测口径标记为 selected_proxy_scope。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 50.0000%，A100 50.0000%，差 +0.0000 个百分点。Top-5 为 910B 100.0000%、A100 100.0000%。前 5 名排序一致 9/10。受限类别 Top-1 为 910B 100.0000%、A100 100.0000%，Top-5 为 910B 100.0000%、A100 100.0000%。
- 全量共 4,995 张。Top-1 预测一致 4,988/4,995。910B Top-1 42.0420%，A100 42.0220%，差 +0.0200 个百分点。Top-5 为 910B 64.1842%、A100 64.1441%。前 5 名排序一致 4,831/4,995。受限类别 Top-1 为 910B 64.1642%、A100 64.1441%，Top-5 为 910B 76.6366%、A100 76.6366%。
- 910B 同步前向 18.731 秒（3.750 ms/图），A100 前向 39.534 秒（7.915 ms/图）。
- 910B 原生计时 56.992 秒，A100 原生计时 173.911 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
