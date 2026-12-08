# YOLOE 昇腾 910B 适配

项目指定的 YOLOE-11s prompt-free 权重已在昇腾 910B2C 的 `npu:0` 上完成 10 张 LVIS minival 图像的冒烟推理与统一评测。

## 实际修改

- `inference/native/npu_yoloe.py` 使用原版 MobileCLIP-BLT 在 CPU 预计算固定词表。检测词表沿用 OpenCLIP tokenizer，LVIS 类别匹配沿用 OpenAI CLIP tokenizer。YOLOE 词表融合、模型前向和原公式的 Top-1 类别匹配在 `npu:0` 执行。NMS 由现有 torchvision 算子回退到 CPU，无需自定义算子。验证器计时使用 NPU 同步。
- `inference/native/run_model.py` 接入上述路径，保留原始 minival 顺序、10 图范围、官方验证器和预测格式。选图清单随运行目录保存，统一 `evaluate.py` 使用项目 COCO bbox 协议和原 LVIS 标注。
- `inference.py` 和 `inference/entrypoint.json` 接入 NPU 原生入口，分别为冒烟和全量创建运行目录，拒绝覆盖。
- `requirements.txt`、`inference/environment.json` 及共享环境清单和模型映射已更新。复用共享检测环境及随模型提供的 YOLOE、CLIP、MobileCLIP 源码。移除该模型清单里的 CUDA 专用包。OpenCLIP 2.26.1 wheel 已保存在共享检测环境的 `wheels/` 并安装。
- `README.md` 增加本记录入口并更新默认输出。旧失败记录已清理。

## 环境和命令

复用 `npu-detection-cann850-py311-torch271`。实测 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2。以下命令从 `detection/gaoyonghan/` 执行。若目录已存在，为推理与评测使用同一个新目录名。

```bash
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"

python models/jameslahm--yoloe/inference.py --phase smoke --max-images 10 --output-root result/run_smoke_910b
python evaluate.py --run-dir gaoyonghan/models/jameslahm--yoloe/result/run_smoke_910b

python models/jameslahm--yoloe/inference.py --phase full --output-root result/run_910b_001
python evaluate.py --run-dir gaoyonghan/models/jameslahm--yoloe/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `../models/jameslahm--yoloe/requirements.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B2C。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-jameslahm-yoloe-py311}"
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
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 验证结果

- 本次运行生成的类别映射与历史 CUDA 预测逐条核对。历史预测覆盖 4,575 个标签和 4,809,000 条检测，匹配后的类别 ID 全部一致。[历史类别映射对照](result/run_smoke_910b/historical_category_mapping_check.json)
- 10 张图共生成 10,000 条检测。项目统一 COCO bbox AP 为 33.8511%，AP50 为 47.1863%，AP75 为 34.4658%。同一批图用历史 CUDA 预测复算 AP 为 33.5051%，差值 +0.3459 个百分点。[冒烟评测](result/run_smoke_910b/evaluation_summary.json) [CUDA 对照](result/run_smoke_910b/cuda_comparison.json)
- NPU 同步前向平均 60.57 ms/图，后处理平均 319.62 ms/图，CPU 文本预计算 60.53 秒。耗时来自本次冒烟验证器。[原生状态](result/run_smoke_910b/m023/npu/m23-yoloe/status.json)

所需数据齐全。本阶段未运行 4,809 图全量推理，也未测官方 LVIS Fixed AP。
