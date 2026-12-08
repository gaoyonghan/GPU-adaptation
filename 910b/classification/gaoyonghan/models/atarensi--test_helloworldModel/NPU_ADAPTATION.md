# atarensi--test_helloworldModel NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

- `inference.py` 与 `inference/entrypoint.json` 接收单张 npu:x，并分别保存冒烟和全量。
- `inference/native/run_model.py` 与 `inference/native/models.json` 改用 npu-e07 包版本记录、NPU 模型前向、同步计时与显存统计。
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
  - `/data/lijianxu/classification/gaoyonghan/models/atarensi--test_helloworldModel/inference/native/.runtime/pet_test/images`
  - `/data/lijianxu/classification/gaoyonghan/models/atarensi--test_helloworldModel/inference/native/.runtime/pet_test/index.json`

- 评测资格 `public_replacement`。

- 冒烟 [`run_smoke_002`](/data/lijianxu/classification/gaoyonghan/models/atarensi--test_helloworldModel/result/run_smoke_002/evaluation_summary.json)
- 全量 [`run_910b_001`](/data/lijianxu/classification/gaoyonghan/models/atarensi--test_helloworldModel/result/run_910b_001/evaluation_summary.json)
- A100 历史基线目录名 `full_20261121_092030_2cb937`。
- 两阶段的预测、指标和状态各自保存，由 `/data/lijianxu/classification/evaluate.py` 计算统一指标。

## 验证结果

**冒烟** [run_smoke_002](result/run_smoke_002) · [inference_output.json](result/run_smoke_002/inference_output.json) · [evaluation_summary.json](result/run_smoke_002/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m80-test_helloworldModel](result/run_smoke_002/m080/m80-test_helloworldModel/standardized_classification) | 10 | 10 | 100.0000% | —（not_applicable_fewer_than_five_classes） | 100.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m80-test_helloworldModel](result/run_910b_001/m080/m80-test_helloworldModel/standardized_classification) | 3,669 | 3,669 | 91.6326% | —（not_applicable_fewer_than_five_classes） | 90.7454% |

### 已记录的固定输入、指标和性能对比

- 在 SenseTime_910Bx4_hld 使用 npu:0 和 npu-e07。保持 Oxford-IIIT Pet 冻结测试索引和图像 SHA-256 校验，保留猫狗标签及原 p_dog 输出。
- 固定输入与冒烟 10 张。Top-1 预测与 A100 一致 10/10，排序一致 10/10。Top-1 100.0000%，A100 100.0000%，差 +0.0000 个百分点。犬类概率的 10 个可比值，平均绝对差 0.00043558，最大 0.00147367。
- 全量 3,669 张。Top-1 预测与 A100 一致 3,667/3,669，排序一致 3,667/3,669。Top-1 91.6326%，A100 91.5781%，差 +0.0545 个百分点。犬类概率的 3,669 个可比值，平均绝对差 0.000469733，最大 0.00711954。
- 910B 同步前向 6.917 秒，平均 1.885 ms/图。A100 归档缺少独立前向计时。原运行器记录耗时为 910B 54.256 秒、A100 158.198 秒，含各自的数据读取与运行时开销。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
