# nvidia/nemotron-graphic-elements-v1 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 上以 FP32 完成小样本推理和统一 CPU COCO bbox 评测。原评测范围为 ICPR 2022 ChartInfo PMC，原工作区冻结的 560 图。本阶段验证为固定十图通过。

## 实际改动

- `inference/native/run_m48_native.py` 定向加载本地权重并保存原生逐图 JSONL、扁平框和标注。移除旧 CUDA 启动脚本及其路径模板。
- `weights/nvidia/nemotron-graphic-elements-v1/nemotron_graphic_elements_v1/graphic_element_v1.py` 固定模型设备。
- `inference.py` 与 `inference/entrypoint.json` 固定公开设备路径 `npu:0`，自动选择独立的阶段目录并拒绝覆盖。
- `inference/native/npu_runtime.py` 初始化设备、关闭 HF32、同步前向计时。原生 NMS 候选筛选和阈值保留，torchvision NMS 在 CPU 上执行并返回 NPU 索引。
- `requirements.txt` 和 `inference/environment.json` 登记实测依赖。`inference/local_paths.json` 去掉对迁移入口的旧路径重写，移除旧环境安装脚本及模板。
- `README.md` 更新执行命令，`delivery_status.json` 和共享环境 CSV 登记冒烟状态。

沿用 NVIDIA `define_model` 与 YOLOX 1024 输入、FP32、conf 0.01、IoU 0.25、后处理阈值 0.1、原 class-agnostic NMS 和十类像素框映射。

按补齐的源清单核对固定十张图的 SHA-256，使用原 560 图 COCO 标注。原工作区协议的 CPU COCO bbox 指标以统一入口计算。

固定框算子校验中，`nms` 和 `batched_nms` 从 NPU 输入返回的索引与同输入的 CPU torchvision 结果完全相同。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。模型运行依赖见 `requirements.txt` 及 `../../environment/model_environment.csv`。 [Ascend 官方兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) · [目录参考](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

从模型目录运行。数据根默认解析为 `../../../../dataset`，也可用 `MODEL_DATASET_ROOT` 指定。复跑时在推理和评测命令中同时换用新的输出目录名。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-graphic-elements-v1/result/run_smoke
```

全量运行命令如下。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-graphic-elements-v1/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-nvidia-nemotron-graphic-elements-v1-py311}"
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

图像 ID 为 `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`。A100 参考来自 `result/a100_two_step_smoke_20261117`。已对齐十张图的 ID、文件名、尺寸、类别，以及 195 个标注框。使用同一 `evaluate.py` 逻辑复算 A100 同样本预测。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 73.2039% | 73.3201% | +0.1162 |
| AP50 | 85.7143% | 85.7143% | +0.0000 |
| AR100 | 75.4360% | 75.5789% | +0.1429 |

A100 / 910B 预测框数为 197 / 197。同图同类按最大总 IoU 一对一匹配，197 对达到 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.01359 / 0.5171 px，置信度绝对差为 0.000556 / 0.003781。

十次同步 YOLOX wrapper 调用，含原生框后处理与 NMS。A100 0.8815 s，910B 1.8902 s，时长比 2.144。 [固定输入比较](result/run_smoke/fixed_input_comparison.json)

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 560 张图像。AP 70.6527%、AP50 81.6220%、AP75 79.0625%、AR100 76.8598%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0084 个百分点。
