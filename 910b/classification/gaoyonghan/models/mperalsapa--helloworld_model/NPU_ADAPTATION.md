# mperalsapa--helloworld_model NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

## 实际修改的文件

- inference.py 与 inference/entrypoint.json 接受单张 npu:x。移除 A100 计时注入和 CUDA 环境变量。冒烟与全量使用独立目录，通过统一 evaluate.py 评分。
- inference/native/run_model.py、models.json。保留原 Transformers 模型、预处理及猫狗标签。沿用 3,669 张 Oxford-IIIT Pet 代理测试集，记录同步前向和显存。
- requirements.txt 与 inference/environment.json 记录 npu-e07 的实际依赖版本。
- inference/native/setup_env.sh 激活现有 npu-e07 和 CANN，核对运行版本。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/oxford_iiit_pet_test/images.tar.gz`
  - `/data/lijianxu/dataset/oxford_iiit_pet_test/annotations.tar.gz`
  - `/data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/inference/native/.runtime/pet_test/images`
  - `/data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/inference/native/.runtime/pet_test/index.json`

- 评测资格 `public_replacement`。

- 数据或索引 /data/lijianxu/dataset/oxford_iiit_pet_test/images.tar.gz
- 数据或索引 /data/lijianxu/dataset/oxford_iiit_pet_test/annotations.tar.gz
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/inference/native/.runtime/pet_test/images
- 数据或索引 /data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/inference/native/.runtime/pet_test/index.json
- 冒烟 [run_smoke](/data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/result/run_smoke/evaluation_summary.json)
- 全量 [run_910b_001](/data/lijianxu/classification/gaoyonghan/models/mperalsapa--helloworld_model/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m77-helloworld_model](result/run_smoke/m077/m77-helloworld_model/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m77-helloworld_model](result/run_910b_001/m077/m77-helloworld_model/standardized_classification) | 3,669 | 3,669 | 91.6326% | —（not_applicable_fewer_than_five_classes） | 90.7454% |

### 已记录的固定输入、指标和性能对比

- SenseTime_910Bx4_hld 的 npu:3，npu-e07。统一评测口径标记为 public_replacement。
- 固定输入与冒烟共 10 张。Top-1 预测一致 10/10。910B Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。10 个狗类别概率的平均绝对差 0.00043558，最大 0.00147367。
- 全量共 3,669 张。Top-1 预测一致 3,667/3,669。910B Top-1 91.6326%，A100 91.5781%，差 +0.0545 个百分点。3,669 个狗类别概率的平均绝对差 0.000469733，最大 0.00711954。
- 910B 同步前向 7.527 秒（2.051 ms/图），A100 前向 15.026 秒（4.095 ms/图）。
- A100 前向取自 SenseTime_A100_Jump 的 m077/timing/full/process-352548.json，计入 459 次模型前向。
- 910B 原生计时 54.163 秒，A100 原生计时 124.243 秒。该计时包含各运行器的数据读取和处理开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
