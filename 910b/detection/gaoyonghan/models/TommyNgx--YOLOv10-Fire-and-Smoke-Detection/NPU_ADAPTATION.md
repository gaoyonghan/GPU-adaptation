# 昇腾 910B 冒烟复测

2026-12-05 通过小样本推理和统一 CPU COCO bbox 评分。复测原因是原生参数。数据范围为ISFire-4 原协议，前 10 张，类别沿用 Fire/Smoke。本次日志无 NPU 算子回落 CPU 的告警。

## 改动与证据

- `inference.py`、`inference/entrypoint.json` 保留模型原生样本参数，子进程保留 CANN 的 Python 路径。检查阶段与样本数，独立创建输出目录并拒绝覆盖。
- `inference/native/run_m46_native.py` 和 `inference/local_paths.json` 更新有效运行路径，避免旧模板重写入口。原生脚本只接受 0 或 10。通过 --max-images 10 调用 YOLO.val，保留原 dataloader、端到端预测和原生诊断指标。通过 torch.device("npu:0") 选卡并关闭 HF32。首轮日志出现 torchvision NMS 回落 CPU，注册昇腾实现后以新目录复测，日志未再出现该告警。输出根改由公开入口传递。
- `inference/native/npu_nms.py` 在 PrivateUse1 注册 torchvision NMS 的昇腾实现。用 0、3、6 个固定框及 0.5、0.7 两个阈值对比 CPU torchvision，保留索引均一致。
- `resources/runtime/project/timing_runtime/sitecustomize.py` 对 PyTorch 模型调用在前后同步 `npu:0`。模型调用计时包含 Ultralytics 预热，样本前向见原始计时记录。
- `requirements.txt`、`inference/environment.json` 和 `../../environment/model_environment.csv` 登记实际依赖与环境。模型依赖由 `../../environment/npu-detection-cann850-py311-torch271.txt` 引用。

## 环境与命令

复用 `npu-detection-cann850-py311-torch271`。实测 Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu 和 torch-npu 2.7.1.post2。
从模型目录激活。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
```

冒烟用新结果目录。运行路径保持既有 `inference.py`、`weights/`、`result/` 结构。

```bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_local
python ../../../evaluate.py --run-dir gaoyonghan/models/TommyNgx--YOLOv10-Fire-and-Smoke-Detection/result/run_smoke_local
```

全量运行命令如下。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/TommyNgx--YOLOv10-Fire-and-Smoke-Detection/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-tommyngx-yolov10-fire-and-smoke-detection-py311}"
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
## 实测结果

在 `result/run_smoke_910b_002/` 保留预测、评分、状态和前向计时。历史 A100 预测按同图像名、尺寸、类别和标注复核后，用独立的临时评分输入交由同一 `evaluate.py` 复算。按图像和类别做一一框匹配，统计 IoU 至少 0.95 的匹配误差。详见运行目录的 `fixed_input_comparison.json`。

| 分组 | 样本数 | 910B AP | A100 AP | 差值（百分点） | 匹配框 / NPU 框 | 坐标最大误差（px） | 置信度最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 所选子集 | 10 | 29.5977% | 29.5977% | +0.0000 | 135/135 | 0.0010 | 0.000000 |

本节记录先前的冒烟验证。全量 AP 见下文。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 703 张图像。AP 25.7719%、AP50 48.4102%、AP75 24.2572%、AR100 45.2010%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
