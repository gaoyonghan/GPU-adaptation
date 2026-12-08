# DETA Swin-Large 昇腾 910B 适配记录

## 适配状态

已完成 NPU 入口、纯 PyTorch 注意力替代路径和 COCO 全量评测。全量评测使用独立的 `result/run_910b_001` 目录。

## 实际修改

- `inference/native/run_model.py` 和对应 `inference/path_templates/.../run_model.py`
  - 设备入口固定为 `npu:0`，拒绝 `cuda:*`、CPU 和自动回退。
  - Transformers DETA 配置启用 `disable_custom_kernels=True`，绕过 CUDA 多尺度可变形注意力扩展，使用 Transformers 内置 `grid_sample` 和张量运算实现。
- `inference/entrypoint.json`
  - 执行设备和计时设备改为 `npu:0`，移除 CUDA 可见设备变量。
- `resources/runtime/project/timing_runtime/sitecustomize.py`
  - 每次顶层模型调用开始和结束时同步配置的 NPU 设备，进程计时日志记录 `selected_npu_device`。
- `requirements.txt`、`inference/environment.json`
  - 清理 NVIDIA CUDA、cuDNN、NCCL、Triton 等专用包，登记共享 910B 环境所需的 torch、torchvision、torch-npu、Transformers、timm、COCO 评测依赖。
- `environment/model_environment.csv`
  - 将本模型映射到 `npu-detection-cann850-py311-torch271.txt`。

## 验证结果

环境使用 CANN 8.5.0、Python 3.11.17、torch 2.7.1+cpu、torch-npu 2.7.1.post2，激活方式：

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/jozhang97--deta-swin-large
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
```

从模型目录执行全量推理（不复用冒烟结果）：

```bash
python inference.py --phase full --output-root result/run_910b_001
```

从 detection 目录执行统一全量评测：

```bash
cd /data/lijianxu/detection
python evaluate.py \
  --run-dir gaoyonghan/models/jozhang97--deta-swin-large/result/run_910b_001
```

全量推理结果、预测文件、指标输入和状态文件均写入 `result/run_910b_001`。评测脚本已迁移到 `/data/lijianxu/detection/evaluate.py`，不再使用 `gaoyonghan/evaluate.py`。冒烟结果保留在独立的 `result/run_smoke` 目录。模型设备为 `npu:0`，float32。日志报告 `torchvision::nms` 在 NPU 上回退 CPU，这是现有 torchvision 实现的运行时 fallback，未新增手写算子或 CUDA 扩展。

## 环境激活和执行顺序

在 910B 主机上按以下顺序执行：

```bash
cd /data/lijianxu/detection/gaoyonghan/models/jozhang97--deta-swin-large
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase full --output-root result/run_910b_001
cd /data/lijianxu/detection
python evaluate.py --run-dir gaoyonghan/models/jozhang97--deta-swin-large/result/run_910b_001
```

全量评测完成后，`result/run_910b_001/inference_output.json`、`detection_export_full.json`、`unified_scoring.json` 和各自 bundle 内的 `predictions.json`、`metrics.json`、`status.json` 是本次独立结果文件。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-jozhang97-deta-swin-large-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-cann850-py311-torch271.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-cann850-py311-torch271.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 全量评测结果

`result/run_910b_001` 已完成 5000/5000 张 COCO val2017 图像推理，设备为 `npu:0`，float32。迁移后的 `/data/lijianxu/detection/evaluate.py` 返回 `completed`，覆盖 80 类、499989 条预测，0 张空预测图像。

| 指标 | 数值 |
| --- | ---: |
| AP | 0.625581 |
| AP50 | 0.799709 |
| AP75 | 0.690688 |
| AP_small | 0.477075 |
| AP_medium | 0.670236 |
| AP_large | 0.771261 |
| AR1 | 0.429845 |
| AR10 | 0.724193 |
| AR100 | 0.772134 |

`run_910b_001` 的运行器总耗时为 1316.48 秒，包含数据准备、模型加载、推理、预测写入和原生 COCO 计分。该次运行的前向计时钩子缺少显式 NPU 同步，不能用于与 A100 前向耗时直接比较。修复后的复跑使用独立的 `result/run_910b_003`。

## 迁移后的全量复跑（未启用 NPU 同步修复）

从项目父目录执行。

```bash
cd detection/gaoyonghan/models/jozhang97--deta-swin-large
source "${ASCEND_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase full --output-root result/run_910b_002
python ../../../evaluate.py --run-dir gaoyonghan/models/jozhang97--deta-swin-large/result/run_910b_002
```

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_002`。该次运行保留为修复前基线。

覆盖 5000 张图像。AP 62.5581%、AP50 79.9709%、AP75 69.0688%、AR100 77.2134%。

[统一评测汇总](result/run_910b_002/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 +0.0025 个百分点。

## NPU 同步计时修复后的验证

在 `resources/runtime/project/timing_runtime/sitecustomize.py` 中，`CODEX_TIMING_DEVICE=npu:0` 时，模型调用前后均调用 `torch_npu.npu.synchronize(0)`。这与 A100 路径中调用 `torch.cuda.synchronize(0)` 的计时边界一致。

修复后的独立结果目录为 `result/run_910b_003`。全量推理和迁移后的 `/data/lijianxu/detection/evaluate.py` 均成功完成，覆盖 5000/5000 张图像。主计时进程记录 5000 次模型调用，前向计时为 1009.43 秒，进程计时为 1550.67 秒。设备为 `npu:0`，同步标记为 `selected_npu_device`，无计时补丁错误。COCO AP 为 0.625581，AP50 为 0.799709，AP75 为 0.690688，与此前结果一致。
