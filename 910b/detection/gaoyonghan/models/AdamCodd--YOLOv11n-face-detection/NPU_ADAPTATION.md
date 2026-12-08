# AdamCodd/YOLOv11n-face-detection 昇腾 910B 适配记录

## 环境

使用共享环境 npu-detection-cann850-py311-torch271，已在 Ascend 910B2C 的 npu:0 上验证：

- CANN 8.5.0
- Python 3.11.17
- PyTorch 2.7.1+cpu
- torch_npu 2.7.1.post2
- torchvision 0.22.1+cpu
- Ultralytics 8.4.0

模型权重为 weights/AdamCodd/YOLOv11n-face-detection/model.pt，SHA-256 为
f5b3aaa834fd0acde177a0e84577458baa079d1ae5e9f500a9d03ca7d3a54c81。

默认数据集父目录为模型目录相对路径 ../../../../dataset，使用其中的 widerface_val。也可以通过 MODEL_DATASET_ROOT 指定其他数据集父目录。

## 依赖

依赖已经随 `npu-dxx-detectionx` 和 `npu-detection-cann850-py311-torch271` 两个环境目录交付。迁移时可直接复用这两个目录中的已安装依赖。依赖版本仍以 `npu-detection-cann850-py311-torch271.txt` 为准。

已安装并验证的关键版本为 torch 2.7.1+cpu、torchvision 0.22.1+cpu、torch_npu 2.7.1.post2、Ultralytics 8.4.0、numpy 1.26.4、scipy 1.12.0、Pillow 11.1.0、opencv-python 4.11.0.86、pycocotools 2.0.8 和 Cython 3.0.12。原 requirements.txt 中的 CUDA、NVIDIA CUDA wheel 和 Triton 依赖已删除。

## 在新容器创建独立环境

也可以在目标容器按 `../../environment/model_environment.csv` 为本模型登记的环境映射 `npu-detection-cann850-py311-torch271.txt` 新建环境，而不迁移两个现有环境目录。目标容器需要 Python 3.11.17、已安装并配置的 Ascend 910B 驱动和 CANN 8.5.0。准备 `WHEELHOUSE` 时，应包含该清单及其递归引用的 requirements 文件所需全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。PyTorch、torchvision 和 torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

```bash
: "${WHEELHOUSE:?请设置包含完整 Python 3.11 依赖 wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/adamcodd-yolo11n-910b}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r ../../environment/npu-detection-cann850-py311-torch271.txt
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r ../../environment/npu-detection-cann850-py311-torch271.txt
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, torch_npu.__version__, ultralytics.__version__, "NPU available:", torch.npu.is_available())'
```

将 `MODEL_ENV_ROOT` 和 `WHEELHOUSE` 设置为目标容器中的实际路径。环境检查通过后，在同一 Bash 会话中运行下方的推理和评测命令。

## 910B 推理评测指令

以下命令从模型目录执行。可用 `MODEL_ENV_ROOT` 和 `CANN_ROOT` 覆盖环境位置。数据集默认由模型目录下的 `paths.json` 解析，也可通过 `MODEL_DATASET_ROOT` 指定。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

~~~bash
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${CANN_ROOT:-/usr/local/Ascend/cann}/set_env.sh"

export YOLO_AUTOINSTALL=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# 在缺少可用的 WIDER FACE CPU 评分扩展时编译。
(
  cd /data/lijianxu/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection/inference/native/assets/widerface_evaluator
  python -c 'from bbox import bbox_overlaps' || python setup.py build_ext --inplace
)

python inference.py --phase full --output-root result/run_910b_002
python ../../../evaluate.py --run-dir "$PWD/result/run_910b_002"
~~~

从模型目录复跑冒烟时，可在同一环境下使用以下两条命令。每次复跑应使用新的输出目录。

~~~bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_003
python ../../../evaluate.py --run-dir "$PWD/result/run_smoke_003"
~~~

历史冒烟结果位于 `result/run_smoke_002`。10 张图的 COCO AP 为 0.351198，AP50 为 0.636028，AP75 为 0.339247，AR100 为 0.386061。

## 实际适配修改

- inference.py：固定使用模型的 NPU 推理入口，并为 smoke 与 full 创建独立结果目录。
- inference/entrypoint.json：移除原 CUDA 设备参数，使用 NPU 运行参数。
- inference/native/run_widerface.py：保留 WIDER FACE 样本顺序、PIL RGB 预处理、640 输入、FP32、置信度阈值 0.001、NMS IoU 0.7、最大检测数 3000、原图像素 xywh 输出和 CPU 评分数据格式。
- inference/native/npu_predictor.py：显式使用 torch.device("npu:0")，关闭 HF32，在 NPU 上注册 torch_npu.npu_nms_v4，并使用 NPU 同步记录前向时间。
- inference/prepare.py 及 inference/output_format/：保留项目标准检测输出和 COCO 评测输入转换。
- requirements.txt：移除 CUDA、NVIDIA CUDA wheel 和 Triton 依赖，使用 CPU PyTorch wheel 加 torch_npu。
- inference/environment.json：记录实际安装版本。
- README.md：记录模型、数据集、环境和运行方式。

## 验证结果与问题处理

- 910B 基础矩阵乘法验证通过。
- 首轮运行发现 torchvision::nms 回退 CPU。已改用 torch_npu.npu_nms_v4，并对空输入、同分框、IoU 阈值边界以及最多 8400 个候选框进行了验证，输出索引和顺序与 CPU torchvision.ops.nms 一致。
- 固定输入的 CPU 与 NPU 预处理张量逐元素一致。原始输出坐标最大绝对误差为 8.545e-4，置信度最大绝对误差为 5.513e-7。

## 910B 全量评测结果

2026-12-05 从项目父目录逐条执行本页的全量命令，验证了共享环境和 CANN 激活、WIDER FACE CPU 扩展导入、NPU 推理、评分包转换和迁移后的统一 CPU 评测。覆盖验证集的 3,226 个唯一图像 ID，共输出 367,561 个预测框。原生评分状态为 `complete`，统一评分状态为 `completed`。

与历史 A100 全量结果 `result/run_002` 使用相同的模型权重、WIDER FACE MAT 标注、COCO 评分标注和主要推理参数。

| 指标 | A100 历史 | 910B 全量 | 差异（百分点） |
| --- | ---: | ---: | ---: |
| COCO AP | 33.8944% | 33.8963% | +0.0019 |
| COCO AP50 | 59.6668% | 59.6766% | +0.0097 |
| COCO AP75 | 34.7984% | 34.7926% | −0.0058 |
| COCO AR100 | 37.9960% | 38.0016% | +0.0056 |
| WIDER FACE Easy AP | 94.2807% | 94.2721% | −0.0086 |
| WIDER FACE Medium AP | 92.3107% | 92.3077% | −0.0029 |
| WIDER FACE Hard AP | 81.2721% | 81.2748% | +0.0026 |

3,226 次同步前向调用的吞吐为 233.70 图/秒，历史 A100 为 102.21 图/秒。910B 的图像循环耗时 84.70 秒，包含读取、解码、预热、推理及写出。两次运行的平台、软件和宿主条件有差异。

[统一评分摘要](result/run_910b_001/evaluation_summary.json) · [WIDER FACE 指标](result/run_910b_001/m026/metrics.json) · [计时](result/run_910b_001/m026/timing.json) · [运行日志](result/run_910b_001/run.log)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_002`。

覆盖 3226 张图像。AP 33.8963%、AP50 59.6766%、AP75 34.7926%、AR100 38.0016%。

[统一评测汇总](result/run_910b_002/evaluation_summary.json)
