# touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/eval_m90_proxy.py。保留原 ViT、处理器和五类各 10 张的诊断代理集。模型前向使用指定 NPU，类别准确率和混淆矩阵使用原 CPU 评分。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/resources/runtime/project/datasets/proxy90/manifest.jsonl`
  - `/data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/resources/runtime/project/datasets/proxy90/images`

- 评测资格 `selected_proxy_scope`。

- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/resources/runtime/project/datasets/proxy90/manifest.jsonl
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/resources/runtime/project/datasets/proxy90/images
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/touchtech--fashion-images-gender-age-vit-large-patch16-224-in21k-v2/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m090](result/run_smoke/m090/standardized_classification) | 10 | 10 | 40.0000% | —（unavailable_native_output_missing_top5） | 33.3333% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m090](result/run_910b_001/m090/standardized_classification) | 50 | 50 | 38.0000% | —（unavailable_native_output_missing_top5） | 34.6617% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910B 的 npu:0，npu-e07。统一评测口径标记为 selected_proxy_scope。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 40.0000%，A100 40.0000%，差 +0.0000 个百分点。
- 全量共 50 张。Top-1 预测一致 50/50。910B Top-1 38.0000%，A100 38.0000%，差 +0.0000 个百分点。
- 910B 同步前向 3.599 秒（71.983 ms/图），A100 前向 0.883 秒（17.667 ms/图）。
- 910B 原生计时 14.970 秒，A100 原生计时 22.402 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
