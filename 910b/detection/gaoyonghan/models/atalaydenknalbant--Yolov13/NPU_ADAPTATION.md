# atalaydenknalbant--Yolov13 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 完成固定十样本推理及统一 CPU COCO bbox 评测。COCO 2017 val，完整划分 5,000 张。使用已冻结的 yolov13n.pt 和原模型目录自带的 YOLOv13 fork。 本阶段全量评测待验证。

## 环境和运行

复用 `npu-detection-cann850-py311-torch271`，实测为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。按模型的 `requirements.txt` 记录已核验版本，环境映射见 `../../environment/model_environment.csv`。YOLOv13 所需的 py-cpuinfo 和 seaborn 已补装到共享环境。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/atalaydenknalbant--Yolov13/result/run_smoke
```

已存在的结果目录会被拒绝覆盖。复跑更换两条命令中的目录名。

后续全量推理评测命令使用独立目录 `run_910b_001`，已核对推理参数展开。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/atalaydenknalbant--Yolov13/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-atalaydenknalbant-yolov13-py311}"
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
- `inference/native/run_model.py` 和 `inference/native/npu_runtime.py` 接入 FP32 NPU 前向与同步计时。移除 AAttn 的 FlashAttention 导入和设备分支。沿用原 FP32 矩阵乘、稳定 softmax 和位置编码，固定输入与 CPU SDPA 参考的最大绝对误差为 2.38e-7。旧入口误加载共享环境中的 Ultralytics 8.4.0，触发 8.3.63 版本断言，已移除对旧环境的检查并加载原打包 fork。保留置信度 0.001、NMS IoU 0.7、max_det 300。昇腾 NMS 的等阈值行为与 torchvision 有差异，改用原 torchvision CPU 实现并把索引传回 NPU。
- inference/native/npu_predictor.py 接入原 fork 的 DetectionPredictor、原 torchvision NMS 与同步前向计时。上游 ultralytics/nn/modules/block.py 收敛到 PyTorch 算法，inference/native/source_revisions.json 记录改动文件的上游和适配后哈希。
- `inference/local_paths.json` 移除已迁移入口的路径重写项，并移除对应 A100 启动模板。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实际依赖。公开推理路径已去除 CUDA 入口及专用安装包。随模型交付的历史结果、溯源记录及通用上游源码仍可查阅。
- `README.md` 和 `delivery_status.json` 更新运行入口及十样本验收状态。模型目录对齐 `gaoyonghan/models/<model>/` 和 `gaoyonghan/environment/` 结构。 [GitHub 参考目录](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 固定输入与冒烟结果

固定样本 ID 为 `6818, 37777, 87038, 174482, 252219, 331352, 397133, 403385, 458054, 480985`。从历史 A100 全量记录中提取同样样本的预测，核对图像及评分标注后，用相同 `evaluate.py` 复算。

| 指标 | 历史 A100 同样本 | 昇腾 910B | 差值 |
| --- | ---: | ---: | ---: |
| COCO bbox AP | 39.3589% | 39.3660% | +0.0071 个百分点 |
| AP50 | 53.3692% | 53.3712% | +0.0020 个百分点 |
| AR100 | 49.2692% | 49.2692% | +0.0000 个百分点 |
| 预测框数 | 1594 | 1593 | -1 |
| 十次同步前向 | 0.4750 s | 0.0958 s | 0.20 倍 |

A100 记录去掉单独的 Ultralytics 预热调用，取随后十次 AutoBackend 前向。910B 计时在 predictor 的十次前向中同步。两端计时均覆盖模型前向，预处理、NMS 和评测在计时范围之外。

按同图同类最大总 IoU 一对一匹配，有 1585 对达到 IoU ≥ 0.90。每个框的坐标分量最大绝对差的 P95 / 最大值为 0.1367 / 0.9984 像素。分数绝对差的 P95 / 最大值为 0.0003193 / 0.002868。

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 5000 张图像。AP 40.4910%、AP50 56.4715%、AP75 43.9556%、AR100 57.0717%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
