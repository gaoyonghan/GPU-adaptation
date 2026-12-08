# 昇腾 910B 冒烟复测

2026-12-05 通过小样本推理和统一 CPU COCO bbox 评分。复测原因是补齐数据后复测。数据范围为ICDAR 2019 cTDaR Track A，确认 439 张图与 439 个 XML，选前 10 张。本次日志无 NPU 算子回落 CPU 的告警。

## 改动与证据

- `inference.py`、`inference/entrypoint.json` 保留模型原生样本参数，子进程保留 CANN 的 Python 路径。检查阶段与样本数，独立创建输出目录并拒绝覆盖。
- `inference/native/run_model.py` 和 `inference/local_paths.json` 更新有效运行路径，避免旧模板重写入口。恢复 ICDAR 2019 cTDaR Track A 后原数据适配器通过图像 ID、标注唯一性和预期数量校验。设备与峰值内存 API 改用 torch.npu。移除全量运行必须在同目录先写冒烟状态的门槛，使两个阶段可以独立。保持原 XML 解析与表格类别映射。
- `resources/runtime/project/timing_runtime/sitecustomize.py` 对 PyTorch 模型调用在前后同步 `npu:0`。前向前后同步 `npu:0`，去掉首条后的中位数为 15.02 ms/图。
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
python ../../../evaluate.py --run-dir gaoyonghan/models/TahaDouaji--detr-doc-table-detection/result/run_smoke_local
```

全量命令直接运行完整测试集。已清除 `inference/entrypoint.json` 中会在全量前自动执行冒烟的配置。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/TahaDouaji--detr-doc-table-detection/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-tahadouaji-detr-doc-table-detection-py311}"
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

在 `result/run_smoke_910b_001/` 保留预测、评分、状态和前向计时。历史 A100 预测按同图像名、尺寸、类别和标注复核后，用独立的临时评分输入交由同一 `evaluate.py` 复算。按图像和类别做一一框匹配，统计 IoU 至少 0.95 的匹配误差。详见运行目录的 `fixed_input_comparison.json`。

| 分组 | 样本数 | 910B AP | A100 AP | 差值（百分点） | 匹配框 / NPU 框 | 坐标最大误差（px） | 置信度最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 所选子集 | 10 | 73.4452% | 73.4823% | -0.0371 | 987/1000 | 66.5537 | 0.019410 |

本节记录先前的冒烟验证。全量 AP 见下文。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 439 张图像。AP 65.6457%、AP50 79.4504%、AP75 73.8015%、AR100 81.8322%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
