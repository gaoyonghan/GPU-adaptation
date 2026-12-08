# nvidia--MambaVision-L3-256-21K NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:3`。

## 实际修改的文件

- `weights/nvidia/MambaVision-L3-256-21K/modeling_mambavision.py` 删除 `mamba_ssm` CUDA selective scan 依赖，改为纯 PyTorch 分块递推实现。对累计转移因子下溢保留当前输入项，避免 NPU 上出现 NaN。
- `inference/native/run_model.py` 保留 `npu:x` 执行路径，使用 `torch.npu.Event`、`torch.npu.synchronize()` 和 NPU 内存统计，并支持 smoke 阶段的样本数限制。
- `requirements.txt` 移除 CUDA 专用 `mamba_ssm`。npu-e07 环境补装 `einops==0.8.1`。

- `inference/native/run_model.py`。清理固定后端的旧分支，保留分块 selective scan。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json`、`result/README.md` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights/nvidia/MambaVision-L3-256-21K`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/ImageNet-1K/val`
  - `/data/lijianxu/dataset/ImageNet-1K/LOC_val_solution.csv`
  - `/data/lijianxu/dataset/ImageNet-1K/LOC_synset_mapping.txt`

- 评测资格 `native_registered_scope`。

## 验证结果

**冒烟** [run_smoke_011](result/run_smoke_011) · [inference_output.json](result/run_smoke_011/inference_output.json) · [evaluation_summary.json](result/run_smoke_011/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m147](result/run_smoke_011/smoke/m147/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 80.0000% |

**全量** [run_910b_004](result/run_910b_004) · [inference_output.json](result/run_910b_004/inference_output.json) · [evaluation_summary.json](result/run_910b_004/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m147](result/run_910b_004/full/m147/standardized_classification) | 50,000 | 50,000 | 87.2180% | 98.3200% | 87.0807% |

本次独立冒烟与全量的对应 10 张输入逐项比对，Top-1 与 Top-5 顺序均一致 10/10。

### 已记录的固定输入、指标和性能对比

- 环境：`/data/lijianxu/env/gaoyonghan/classification/npu-e07`
- 软件：CANN 8.5.0、Python 3.11.16、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2
- 设备：SenseTime_910Bx4_hld 的 `npu:3`
- 历史冒烟：`result/run_smoke_009`，10 张图，Top-1 80.00%，Top-5 100.00%，独立状态、预测和评测文件齐全
- Full：`result/run_910b_004`，50,000 张图，Top-1 87.218%，Top-5 98.320%，完成状态、预测和评测文件齐全
- Full 用时：11,756.52 秒
- 前 10 张样本的 Top-1 预测与 A100 基线一致，1 条 Top-5 排序存在差异

## 限制与待办

- `run_smoke_003` 逐时间步 reference 实现超过 24 分钟未产生结果
- `run_smoke_004` 未限制 smoke 样本数，处理全量数据后停止
- `run_smoke_005`、`run_smoke_006` 使用未处理下溢的分块实现，输出为 NaN 或类别 0
- `run_910b_002` 缺少 `einops`，补装依赖后在新目录重新完成验证
