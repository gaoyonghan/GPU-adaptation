# jameslahm/yolov10n 昇腾 910B 适配

Ascend 910B2C 上已用 `npu:0` 与 FP32 完成固定十图推理和统一 CPU COCO bbox 评测。全量 5,000 图推理与评测待验证。

## 环境和运行

复用 `npu-detection-cann850-py311-torch271`，已核验 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。实际依赖已在此目录的 `requirements.txt` 和 `inference/environment.json` 固定，环境映射见 `../../environment/model_environment.csv`。现有环境已满足依赖。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可通过 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/jameslahm--yolov10n/result/run_smoke
```

新推理要求独立的结果目录。复跑时把两条命令中的 `run_smoke` 同时改为新的名称。

后续全量使用独立的目录，以下命令已核对路径与参数。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/jameslahm--yolov10n/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-jameslahm-yolov10n-py311}"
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

- `inference.py` 和 `inference/entrypoint.json` 使用模型相对路径和 `npu:0`，按阶段选择独立输出，拒绝覆盖已有运行。
- `inference/native/run_model.py` 保留原逐图 YOLOv10 predictor、640 输入、0.001 阈值、300 框上限、原类别映射和 NMS-free 后处理。按 COCO 原标注顺序取样。
- `inference/native/npu_runtime.py` 初始化 NPU，关闭 HF32，并同步设备后计时。`inference/native/model_source.py` 和 `inference/SOURCE_LOADING.md` 改为加载并校验随模型交付的 THU-MIG YOLOv10 8.1.34 源码。适配器显式实例化旧版 API 所需的 predictor，使用原生模板执行 letterbox、forward 和导出。
- `inference/local_paths.json` 去掉指向已迁移入口的路径重写项。删除旧 CUDA 环境安装脚本和对应模板。历史结果、溯源资料与随模型交付的上游源码供审计参考。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实测依赖。`README.md` 和 `delivery_status.json` 更新推理入口与冒烟状态。布局沿用 `gaoyonghan/models/<model>/` 与 `gaoyonghan/environment/`。 [参考仓库](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 固定输入和冒烟结果

COCO 2017 val 的固定十图 ID 为 `6818, 37777, 87038, 174482, 252219, 331352, 397133, 403385, 458054, 480985`。A100 基线来自历史 `result/full_20261121_092030_2cb937` 中相同图片的预测。核对标注后，使用同一 `evaluate.py` 的 CPU COCO bbox 评分逻辑复算 A100 子集。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 38.1774% | 38.0976% | -0.0797 |
| AP50 | 52.3653% | 52.2842% | -0.0811 |
| AR100 | 55.2687% | 55.2687% | +0.0000 |

预测框数（A100 / 910B）为 1974 / 1975。同图同类按最大总 IoU 一对一匹配，1970 对达到 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 0.05993 / 0.545 px。分数绝对差的 P95 / 最大值为 0.0002288 / 0.01007。

十次同步推理前向，排除 warmup。A100 为 0.3627 s，910B 为 0.0576 s，时长比 0.159。 这些数据来自固定十图，计时不含预处理、后处理与统一评测。

[推理状态](result/run_smoke/inference_output.json) · [评分结果](result/run_smoke/evaluation_summary.json) · [固定输入对比](result/run_smoke/fixed_input_comparison.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 5000 张图像。AP 38.2146%、AP50 53.2858%、AP75 41.4490%、AR100 60.1865%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0073 个百分点。
