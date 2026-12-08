# nvidia/nemotron-table-structure-v1 昇腾 910B 适配

已在 Ascend 910B2C 的 `npu:0` 用 FP32 完成固定十图和统一 CPU COCO bbox 评测。原协议范围为 原评测固定 1,000 图。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。 模型依赖列于 `requirements.txt` 和 `inference/environment.json`，映射到 `../../environment/npu-detection-cann850-py311-torch271.txt`。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从本模型目录运行。数据集默认父目录为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-table-structure-v1/result/run_smoke
```

核对以下全量参数展开和独立输出目录。全量待验证。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/nvidia--nemotron-table-structure-v1/result/run_910b_001
```

新推理拒绝覆盖已有运行目录。复跑时同时更新推理与评测命令中的目录名。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-nvidia-nemotron-table-structure-v1-py311}"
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
## 实际修改

- `inference.py` 和 `inference/entrypoint.json` 固定公开的 `npu:0` 入口，按阶段创建独立结果目录，并解析本地权重和数据路径。
- `inference/native/run_m37_native.py` 保留原工作流。保留官方 `define_model` 和 YOLOX 原预处理、1024 输入、conf 0.01、IoU 0.25、后处理阈值 0.05 和 cell / row / column 类别。模型配置 `weights/nvidia/nemotron-table-structure-v1/nemotron_table_structure_v1/table_structure_v1.py` 固定设备。
- `inference/native/npu_runtime.py` 初始化设备、关闭 HF32 并同步计时。原生 NMS 的候选过滤、阈值和类策略沿用原实现，torchvision NMS 内核在 CPU 执行并将索引送回 `npu:0`。模型前向在昇腾执行。
- `inference/local_paths.json` 移除已迁移入口的旧路径重写。清理旧 CUDA 安装脚本、模板及对应的旧原生启动脚本、模板。历史结果及随附上游源码可供追溯。
- `requirements.txt` 和 `inference/environment.json` 记录运行依赖。`README.md` 与 `delivery_status.json` 更新入口和验收范围。 [目录结构参考](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

沿用工作区先前冻结的 PubTables-1M 结构 1,000 图子集及其 COCO bbox 标注。十张图像、标注和权重 SHA-256 与历史记录一致。

## 固定输入与冒烟结果

固定图像 ID 为 `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`。A100 预测来自 `result/a100_two_step_smoke_v2_20261117`。核对样本与评测标注后，用统一 `evaluate.py` 的 CPU COCO bbox 逻辑对同十张图复算。两端标注框最大误差为 0 px。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 57.8525% | 57.8526% | +0.0001 |
| AP50 | 88.7470% | 88.7470% | -0.0000 |
| AR100 | 64.6962% | 64.7003% | +0.0041 |

预测框数为 1069（A100）和 1069（910B）。同图同类按最大总 IoU 一对一匹配，1069 对 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.0885 / 1.246 px。分数绝对差的 P95 / 最大值为 0.0003459 / 0.0081。

十次同步 YOLOX wrapper，含原始框后处理和 NMS。A100 0.7823 s，910B 1.5691 s。时长比 2.006。 包括首张调用开销。

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json) · [固定输入比较](result/run_smoke/fixed_input_comparison.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 1000 张图像。AP 47.6263%、AP50 83.3507%、AP75 48.9553%、AR100 58.1664%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 +0.0061 个百分点。
