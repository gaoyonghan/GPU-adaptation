# 昇腾 910B 适配

在昇腾 910B2C 的 `npu:0` 完成 16 图冒烟推理和统一 CPU COCO bbox 评测。全量评测结果见下文。

## 环境与命令

复用 `npu-detection-cann850-py311-torch271`，CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2。依赖见 [requirements.txt](requirements.txt)。

入口自动加载同级 `npu-fashion-detection-py311`，使用 TorchMetrics 1.4.1 与 Pydantic 2.10.6。数据读取使用 PyArrow 19.0.1，图像变换使用 Albumentations 1.4.24。

以下命令从 `detection/gaoyonghan/` 执行。若结果目录已存在，给推理和评测指定同一个新目录。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"
python models/yainage90--fashion-object-detection/inference.py --phase smoke --output-root result/run_smoke
python ../evaluate.py --run-dir gaoyonghan/models/yainage90--fashion-object-detection/result/run_smoke

python models/yainage90--fashion-object-detection/inference.py --phase full --output-root result/run_910b_001
python ../evaluate.py --run-dir gaoyonghan/models/yainage90--fashion-object-detection/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-fashion-py311.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B2C。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-yainage90-fashion-object-detection-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-fashion-py311.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-fashion-py311.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 文件修改

- `inference.py` 和 `inference/entrypoint.json` 固定 `npu:0`，保留 CANN Python 搜索路径，按阶段创建独立目录并拒绝覆盖。
- `inference/native/run_batch8.py` 及其现有路径模板改用模型相对路径和本次运行目录。
- `inference/native/npu_runtime.py` 注册 NPU 并禁用 HF32，`resources/runtime/project/timing_runtime/sitecustomize.py` 对模型调用进行 NPU 同步计时。
- `requirements.txt`、`inference/environment.json` 更新为实际运行依赖，移除 CUDA wheel 和 CUDA 专用包。
- `README.md` 链接 910B 验证记录，并同步默认全量结果路径。

测试分片为 `supplemental_20260905/model30/test-00000-of-00001.parquet`，保持作者 batch 8 的顺序、填充和移除 pixel mask 的行为。原 TorchMetrics 和 COCOeval 在 CPU 运行。完整分片共 5,544 行。

## 实测结果

使用 [`run_smoke`](result/run_smoke) 的独立状态、预测和指标文件。统一 bbox AP 为 84.5162%，AP50 为 93.6892%。

历史 A100 预测在相同样本和统一评测器上复算为 84.5162% AP，绝对差值小于 0.0001 个百分点。同图同类 IoU ≥ 0.5 一对一配对 1597 框，NPU/A100 各有 1600/1600 条检测。匹配框 xywh 最大坐标误差的 P95 为 0.1826 像素，最大值 1.2310 像素，置信度平均绝对误差为 0.000034。完整样本与误差记录见 [fixed_input_comparison.json](result/run_smoke/fixed_input_comparison.json)。

同一 16 图的两个 batch 前向合计为 NPU 2.094 秒、A100 0.669 秒。包含各进程的首批前向。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 5544 张图像。AP 80.6312%、AP50 94.5031%、AP75 88.5231%、AR100 88.5896%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0017 个百分点。
