# Aryn--deformable-detr-DocLayNet 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 完成固定十样本推理及统一 CPU COCO bbox 评测。DocLayNet competition，完整划分 498 页。沿用 supplemental_20260905/model19 下的预备标注、图像归档及类别映射。 本阶段全量评测待验证。

## 环境和运行

复用 `npu-detection-cann850-py311-torch271`，实测为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。按模型的 `requirements.txt` 记录已核验版本，环境映射见 `../../environment/model_environment.csv`。YOLOv13 所需的 py-cpuinfo 和 seaborn 已补装到共享环境。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/Aryn--deformable-detr-DocLayNet/result/run_smoke
```

已存在的结果目录会被拒绝覆盖。复跑更换两条命令中的目录名。

后续全量推理评测命令使用独立目录 `run_910b_001`，已核对推理参数展开。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/Aryn--deformable-detr-DocLayNet/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-aryn-deformable-detr-doclaynet-py311}"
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
## 文件改动和问题处理

- `inference.py` 和 `inference/entrypoint.json` 固定使用 `npu:0`，从脚本位置解析模型与数据路径，并按阶段创建独立结果目录。
- `inference/native/run.py` 和 `inference/native/npu_runtime.py` 接入 FP32 NPU 前向与同步计时。保留慢速图像处理器、FP32、top_k 100、置信度 0 和过滤占位类别 N/A。配置禁用专用内核，使用 Transformers 4.50.0 原生 PyTorch 多尺度可变形注意力，保持双线性采样、零填充和 align_corners=False。固定两层输入与同一 CPU 实现最大绝对误差为 1.19e-7。统一评测报告 pooled COCO 指标，模型原有分域计算函数保留。
- `inference/local_paths.json` 移除已迁移入口的路径重写项，并移除对应 A100 启动模板。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实际依赖。公开推理路径已去除 CUDA 入口及专用安装包。随模型交付的历史结果、溯源记录及通用上游源码仍可查阅。
- `README.md` 和 `delivery_status.json` 更新运行入口及十样本验收状态。模型目录对齐 `gaoyonghan/models/<model>/` 和 `gaoyonghan/environment/` 结构。 [GitHub 参考目录](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 固定输入与冒烟结果

固定样本 ID 为 `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`。从历史 A100 全量记录中提取同样样本的预测，核对图像及评分标注后，用相同 `evaluate.py` 复算。

| 指标 | 历史 A100 同样本 | 昇腾 910B | 差值 |
| --- | ---: | ---: | ---: |
| COCO bbox AP | 64.3707% | 64.3660% | -0.0047 个百分点 |
| AP50 | 84.6934% | 84.6320% | -0.0614 个百分点 |
| AR100 | 76.7349% | 76.7538% | +0.0189 个百分点 |
| 预测框数 | 1000 | 1000 | +0 |
| 十次同步前向 | 1.8558 s | 2.9732 s | 1.60 倍 |

两端使用同十样本同步模型前向总耗时，包含首张的初始化开销。计时在模型外部，预处理、后处理和评测在计时范围之外。 A100 取原运行的首个独立十图进程。

按同图同类最大总 IoU 一对一匹配，有 996 对达到 IoU ≥ 0.90。每个框的坐标分量最大绝对差的 P95 / 最大值为 0.1748 / 5.473 像素。分数绝对差的 P95 / 最大值为 0.0009015 / 0.06736。

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 498 张图像。AP 59.7822%、AP50 78.0540%、AP75 63.5364%、AR100 74.2835%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
