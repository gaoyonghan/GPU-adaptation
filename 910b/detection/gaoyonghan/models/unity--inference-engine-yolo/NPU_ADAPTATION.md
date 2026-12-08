# 昇腾 910B 适配

Unity 提供的 `yolov8n.onnx` 已接入项目推理入口，在昇腾 910B2C 的 `npu:0` 完成 COCO val2017 10 图冒烟和统一 CPU COCO bbox 评测。验证范围为项目指定的 YOLOv8n 权重。

## 修改文件

- `inference/native/build_om.py` 将固定输入的 ONNX 图转换为 opset 13，保留 Split 的显式切分长度，移除 Reshape 的默认属性 `allowzero=0`，并调用 CANN ATC 编译为 Ascend910B2 OM。
- `weights/unity/inference-engine-yolo/models/yolov8n.ascend910b2.om` 和同名 JSON 记录编译产物、原 ONNX 元数据及两个权重的 SHA-256。OM 输入为 FP16 `1×3×640×640`，输出为 FP16 `1×84×8400`。
- `inference/native/npu_runtime.py` 使用 AscendCL 在逻辑设备 0 上同步执行 OM，复用设备缓冲区并释放 ACL 资源。使用 CANN 自带算子。
- `inference/native/run_model.py` 接回原 COCO 样本选择和 Ultralytics 预处理、CPU NMS、坐标还原及标签映射。阈值为置信度 0.001、NMS IoU 0.7，每图上限 300。模型自身的计时采用同步 `acl.mdl.execute`，评测通过项目 `evaluate.py` 执行。
- `inference/entrypoint.json` 启用 `npu:0` 执行和 COCO 评分输出。冒烟和全量各有独立的默认运行目录，入口拒绝覆盖。
- `requirements.txt`、`inference/environment.json`、`../../environment/model_environment.csv` 及共享环境清单登记实际运行依赖和模型映射。OM 运行依赖 CANN 提供的 `acl`，PyTorch CPU 版用于预处理和后处理。该模型的运行清单已移除 ONNX Runtime CANN 和 torch-npu。
- `README.md` 更新结果路径和本验证记录的入口。

## 环境和复现

运行复用 `npu-detection-cann850-py311-torch271`，实测使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu 和 Ultralytics 8.4.0。共享环境无需额外安装运行依赖。构建脚本另用 ONNX 1.23.2 做图校验，已在现成的 ONNX 环境中复用该包。复编译时，在构建 Python 环境中准备该版本，并让 ATC 的 `python3-config` 指向可用的 Python 3.11。本次已编译的 OM 随模型目录提供。

以下命令从 `detection/gaoyonghan/` 执行。已有同名运行目录时，推理和评测传入同一个新的目录名。

```bash
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `../models/unity--inference-engine-yolo/requirements.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B2C。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-unity-inference-engine-yolo-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "requirements.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "requirements.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, acl; print(torch.__version__, "AscendCL Python module is available")'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
# 冒烟
python models/unity--inference-engine-yolo/inference.py --phase smoke --max-images 10 --output-root result/run_smoke_002
python evaluate.py --run-dir gaoyonghan/models/unity--inference-engine-yolo/result/run_smoke_002

# 全量命令
python models/unity--inference-engine-yolo/inference.py --phase full --output-root result/run_910b_001
python evaluate.py --run-dir gaoyonghan/models/unity--inference-engine-yolo/result/run_910b_001
```

## 验证结果

- 固定输入探针覆盖零输入和 10 张 COCO 图像。转换前后的 ONNX 在 ONNX Runtime CPU 上逐元素一致。10 张实图的 OM 原始输出最大绝对误差为框参数 3.375 像素、类别分数 0.01477。置信度 ≥ 0.25 的 55 个检测按同类别、IoU ≥ 0.95 全部匹配。按原置信度 0.001 做 NMS 时，有 3 张图的检测数不同。
- 正式入口在 COCO 标注顺序的前 10 张图上完成推理，输出 1,711 条检测。统一评测 AP 36.8119%、AP50 49.9634%、AP75 42.2982%。同图、同标注重算历史 CUDA 预测得到 AP 36.5178%，差值 +0.2941 个百分点。 [统一评测](result/run_smoke_002/evaluation_summary.json) [CUDA 对照](result/run_smoke_002/cuda_comparison.json)
- NPU 同步模型执行均值 0.826 ms/图，计时排除预热和拷贝。历史 CUDA 全量日志的同步顶层模型调用均值为 5.383 ms/图，样本数量与计时范围不同。 [NPU 状态和计时](result/run_smoke_002/m040/m40-inference-engine-yolo/status.json)

本阶段只执行冒烟，全量 COCO val2017 指标待验证。所需 COCO 归档齐全。
