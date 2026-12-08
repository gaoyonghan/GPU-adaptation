# nvidia/nemotron-page-elements-v3 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 上以 FP32 完成小样本推理和统一 CPU COCO bbox 评测。原评测范围为 DocLayNet test，4,999 图，以及 InfoDet test，432 图。本阶段验证为两个子任务各十图通过。

## 实际改动

- 本轮更新 `README.md`、`delivery_status.json` 和本文，登记双分支验证结果。现有 `inference.py`、`inference/native/run_model.py`、`adapters.py` 和 `dataset_io.py` 直接执行了两个分支。

沿用现有 `npu:0` YOLOX、1024 输入、FP32、原分类阈值和后处理。两个分支分别使用各自的原样本顺序、类别映射和标注。

这次复用上一轮的 NPU 代码和依赖，并从完整 DocLayNet ZIP 及补齐的 InfoDet 路径各选十张。新输出 `run_smoke_002`，保留上一轮仅含 DocLayNet 的 `run_smoke`。原联合协议使用两个公开划分，其中 InfoDet 部分类别标注由图像语义生成。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。模型运行依赖见 `requirements.txt` 及 `../../environment/model_environment.csv`。 [Ascend 官方兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) · [目录参考](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

从模型目录运行。数据根默认解析为 `../../../../dataset`，也可用 `MODEL_DATASET_ROOT` 指定。复跑时在推理和评测命令中同时换用新的输出目录名。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke_002
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-page-elements-v3/result/run_smoke_002
```

全量待验证，以下命令已核对参数展开。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-page-elements-v3/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-nvidia-nemotron-page-elements-v3-py311}"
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
## 固定输入与冒烟结果

### Doclaynet

图像 ID 为 `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`。A100 参考来自 `result/full_20261121_092030_2cb937`。已对齐十张图的 ID、文件名、尺寸、类别，以及 135 个标注框。使用同一 `evaluate.py` 逻辑复算 A100 同样本预测。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 22.5251% | 22.5251% | +0.0000 |
| AP50 | 46.6486% | 46.6486% | +0.0000 |
| AR100 | 29.0996% | 29.0996% | +0.0000 |

A100 / 910B 预测框数为 86 / 86。同图同类按最大总 IoU 一对一匹配，86 对达到 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.1646 / 0.2229 px，置信度绝对差为 0.0007767 / 0.001586。

十次同步 YOLOX wrapper 调用，含原生框后处理与 NMS。A100 0.6045 s，910B 1.7925 s，时长比 2.965。 [固定输入比较](result/run_smoke_002/fixed_input_comparison_doclaynet.json)

### Infodet

图像 ID 为 `22, 28, 38, 42, 64, 71, 86, 104, 166, 178`。A100 参考来自 `result/full_20261121_092030_2cb937`。已对齐十张图的 ID、文件名、尺寸、类别，以及 24 个标注框。使用同一 `evaluate.py` 逻辑复算 A100 同样本预测。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 46.5347% | 46.5347% | +0.0000 |
| AP50 | 49.0099% | 49.0099% | +0.0000 |
| AR100 | 46.2857% | 46.2857% | +0.0000 |

A100 / 910B 预测框数为 11 / 11。同图同类按最大总 IoU 一对一匹配，11 对达到 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.3004 / 0.3578 px，置信度绝对差为 0.0004681 / 0.0004723。

十次同步 YOLOX wrapper 调用，含原生框后处理与 NMS。A100 0.2091 s，910B 0.2633 s，时长比 1.259。 [固定输入比较](result/run_smoke_002/fixed_input_comparison_infodet.json)

[推理状态](result/run_smoke_002/inference_output.json) · [统一评测](result/run_smoke_002/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 4999 张图像。AP 16.7555%、AP50 32.5010%、AP75 14.4329%、AR100 25.7951%。

覆盖 432 张图像。AP 46.6898%、AP50 49.4408%、AP75 46.2482%、AR100 47.3547%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0207 个百分点、2号评分包 -0.0311 个百分点。
