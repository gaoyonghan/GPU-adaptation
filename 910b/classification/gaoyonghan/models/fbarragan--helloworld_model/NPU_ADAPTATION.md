# fbarragan--helloworld_model NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:2`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 和 `inference/native/models.json` 使用 NPU 前向、同步计时和显存统计，并记录 npu-e07 依赖。
- `requirements.txt` 和 `inference/environment.json` 使用 torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu，移除 CUDA 专用依赖。
- `inference/native/setup_env.sh` 加载 CANN 和已有 npu-e07，检查环境与可见 NPU。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/oxford_iiit_pet_test/images.tar.gz`
  - `/data/lijianxu/dataset/oxford_iiit_pet_test/annotations.tar.gz`
  - `/data/lijianxu/classification/gaoyonghan/models/fbarragan--helloworld_model/inference/native/.runtime/pet_test/images`
  - `/data/lijianxu/classification/gaoyonghan/models/fbarragan--helloworld_model/inference/native/.runtime/pet_test/index.json`

- 评测资格 `public_replacement`。

- 评测数据 `/data/lijianxu/classification/gaoyonghan/models/fbarragan--helloworld_model/inference/native/.runtime/pet_test`
- 冒烟 [`run_smoke`](/data/lijianxu/classification/gaoyonghan/models/fbarragan--helloworld_model/result/run_smoke/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/fbarragan--helloworld_model/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段分别推理并独立保存预测、指标和状态，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m96-helloworld_model](result/run_smoke/m096/m96-helloworld_model/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m96-helloworld_model](result/run_910b_001/m096/m96-helloworld_model/standardized_classification) | 3,669 | 3,669 | 91.6326% | —（not_applicable_fewer_than_five_classes） | 90.7454% |

### 已记录的固定输入、指标和性能对比

- 在 `SenseTime_910Bx4_hld` 使用 `npu:2` 和 `npu-e07`。沿用 Oxford-IIIT Pet 冻结序列和逐张 SHA-256 核对，保留 cat/dog 标签及原 p_dog 输出。
- 固定输入与冒烟 10 张。Top-1 预测与历史参照一致 10/10，排序一致 10/10。Top-1 100.0000%，历史参照 100.0000%，差 +0.0000 个百分点。犬类概率的 10 个可比值，平均绝对差 0.00043558，最大 0.00147367。
- 全量 3,669 张。Top-1 预测与历史参照一致 3,667/3,669，排序一致 3,667/3,669。Top-1 91.6326%，历史参照 91.5781%，差 +0.0545 个百分点。犬类概率的 3,669 个可比值，平均绝对差 0.000469733，最大 0.00711954。
- 910B 同步前向 6.925 秒，平均 1.888 ms/图。历史参照缺少独立前向计时。原运行器记录耗时为 910B 51.047 秒、历史参照 96.457 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
