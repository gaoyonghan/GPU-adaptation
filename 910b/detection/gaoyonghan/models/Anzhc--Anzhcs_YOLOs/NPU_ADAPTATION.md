# Anzhc--Anzhcs_YOLOs 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 完成固定十样本推理及统一 CPU COCO bbox 评测。LaPa 官方 test，完整划分 2,000 张。采用已冻结的标签 1–9 合并的人脸掩码和外接框。 本阶段全量评测待验证。

## 环境和运行

复用 `npu-detection-cann850-py311-torch271`，实测为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。按模型的 `requirements.txt` 记录已核验版本，环境映射见 `../../environment/model_environment.csv`。YOLOv13 所需的 py-cpuinfo 和 seaborn 已补装到共享环境。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/Anzhc--Anzhcs_YOLOs/result/run_smoke
```

已存在的结果目录会被拒绝覆盖。复跑更换两条命令中的目录名。

后续全量推理评测命令使用独立目录 `run_910b_001`，已核对推理参数展开。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/Anzhc--Anzhcs_YOLOs/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-anzhc-anzhcs-yolos-py311}"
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
- `inference/native/run_anzhc_lapa.py` 和 `inference/native/npu_runtime.py` 接入 FP32 NPU 前向与同步计时。保留 640 输入、原 YOLOv11n face segmentation 权重、置信度 0.001、NMS IoU 0.7、max_det 300 和 retina masks。保留原 RLE 及 CPU 分割 COCOeval。固定张量覆盖空输入、同分框和 IoU 等于阈值。原生昇腾 NMS 在等值边界返回不同索引，采用 torchvision CPU NMS 并将索引移回 npu:0，固定输入得到预期索引 [0, 2, 3]。十图分割 AP 为 26.91%，历史 A100 同图用原分割算法复算为 28.15%，差 −1.24 个百分点。
- inference/native/npu_predictor.py 接入 SegmentationPredictor、原 torchvision NMS 与同步前向计时。
- `inference/local_paths.json` 移除已迁移入口的路径重写项，并移除对应 A100 启动模板。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实际依赖。公开推理路径已去除 CUDA 入口及专用安装包。随模型交付的历史结果、溯源记录及通用上游源码仍可查阅。
- `README.md` 和 `delivery_status.json` 更新运行入口及十样本验收状态。模型目录对齐 `gaoyonghan/models/<model>/` 和 `gaoyonghan/environment/` 结构。 [GitHub 参考目录](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 固定输入与冒烟结果

固定样本 ID 为 `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`。从历史 A100 全量记录中提取同样样本的预测，核对图像及评分标注后，用相同 `evaluate.py` 复算。

| 指标 | 历史 A100 同样本 | 昇腾 910B | 差值 |
| --- | ---: | ---: | ---: |
| COCO bbox AP | 23.8119% | 23.8119% | +0.0000 个百分点 |
| AP50 | 50.7426% | 50.7426% | +0.0000 个百分点 |
| AR100 | 30.0000% | 30.0000% | +0.0000 个百分点 |
| 预测框数 | 177 | 175 | -2 |
| 十次同步前向 | 0.3681 s | 0.0454 s | 0.12 倍 |

A100 记录去掉单独的 Ultralytics 预热调用，取随后十次 AutoBackend 前向。910B 计时在 predictor 的十次前向中同步。两端计时均覆盖模型前向，预处理、NMS 和评测在计时范围之外。

按同图同类最大总 IoU 一对一匹配，有 175 对达到 IoU ≥ 0.90。每个框的坐标分量最大绝对差的 P95 / 最大值为 0.1899 / 1.203 像素。分数绝对差的 P95 / 最大值为 0.0003685 / 0.002944。

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 2000 张图像。AP 19.1698%、AP50 37.7879%、AP75 15.8859%、AR100 35.8150%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
