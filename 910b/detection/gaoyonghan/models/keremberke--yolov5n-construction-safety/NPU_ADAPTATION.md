# keremberke/yolov5n-construction-safety 昇腾 910B 适配

已在 Ascend 910B2C 的 `npu:0` 用 FP16 完成固定十图和统一 CPU COCO bbox 评测。原协议范围为 57 图。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。入口从共享检测环境 `overlays/` 下的 `npu-yolov507006`、`npu-yolov5-common` 加载固定版本。wheel 缓存和重建指令见 [检测环境说明](../../environment/README.md)。 模型依赖列于 `requirements.txt` 和 `inference/environment.json`，映射到 `../../environment/npu-detection-yolov507006.txt`。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从本模型目录运行。数据集默认父目录为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/keremberke--yolov5n-construction-safety/result/run_smoke
```

核对以下全量参数展开和独立输出目录。全量待验证。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/keremberke--yolov5n-construction-safety/result/run_910b_001
```

新推理拒绝覆盖已有运行目录。复跑时同时更新推理与评测命令中的目录名。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-yolov507006.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-keremberke-yolov5n-construction-safety-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-yolov507006.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-yolov507006.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 实际修改

- `inference.py` 和 `inference/entrypoint.json` 固定公开的 `npu:0` 入口，按阶段创建独立结果目录，并解析本地权重和数据路径。
- `inference/native/run_m60_native.py` 保留原工作流。保留 yolov5 7.0.6 原生 `val.run` 与 `save_one_json`、640 输入、默认 batch 16、FP16、conf 0.001、IoU 0.6、max_det 300 和多标签 NMS。
- `inference/native/npu_runtime.py` 初始化设备、关闭 HF32 并同步计时。原生 NMS 的候选过滤、阈值和类策略沿用原实现，torchvision NMS 内核在 CPU 执行并将索引送回 `npu:0`。模型前向在昇腾执行。
- `inference/local_paths.json` 移除已迁移入口的旧路径重写。清理旧 CUDA 安装脚本、模板及对应的旧原生启动脚本、模板。历史结果及随附上游源码可供追溯。
- `requirements.txt` 和 `inference/environment.json` 记录运行依赖。`README.md` 与 `delivery_status.json` 更新入口和验收范围。 [目录结构参考](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

沿用原 17 类归一化标签并验证 native loader 每类 GT 数。所选十张的图像及标签 SHA-256 与历史记录逐一一致。CPU torchvision NMS 需要 FP32，传入的 FP16 坐标和置信度可精确转换到 FP32。固定重叠框测试中，FP16 与 FP32 的 NPU 调用均与同输入的 CPU torchvision 返回索引一致。十图前向偏慢，耗时仅反映这次运行，独立重跑十图得到相同 COCO 指标，前向耗时 2.4938 s。尚无稳态性能数据。

## 固定输入与冒烟结果

固定图像 ID 为 `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`。A100 预测来自 `result/a100_delivery_framework_20261117`。核对样本与评测标注后，用统一 `evaluate.py` 的 CPU COCO bbox 逻辑对同十张图复算。两端标注框最大误差为 0 px。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 27.9008% | 27.8392% | -0.0616 |
| AP50 | 45.3399% | 45.3399% | +0.0000 |
| AR100 | 38.6688% | 37.8896% | -0.7792 |

预测框数为 780（A100）和 779（910B）。同图同类按最大总 IoU 一对一匹配，773 对 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.325 / 1 px。分数绝对差的 P95 / 最大值为 0.00015 / 0.00244。

同步原生模型前向，预热后一个十图批次，排除 NMS。A100 0.1104 s，910B 2.4770 s。时长比 22.446。 

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json) · [固定输入比较](result/run_smoke/fixed_input_comparison.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 57 张图像。AP 22.2933%、AP50 35.9292%、AP75 22.1420%、AR100 29.6979%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0021 个百分点。
