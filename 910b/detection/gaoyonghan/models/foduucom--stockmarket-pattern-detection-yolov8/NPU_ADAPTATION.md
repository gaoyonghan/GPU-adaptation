# foduucom--stockmarket-pattern-detection-yolov8 昇腾 910B 适配

在 Ascend 910B2C 的 `npu:0` 完成固定张量验证、十图推理和统一 CPU COCO bbox 评测。使用 Roboflow stock-pxex9 去重测试集。`stock_pxex9_eval_clean/test` 下 159 张图像及其 YOLO 标签一一匹配。 此固定替代集覆盖 5/6 类。缺少正样本的类别为 StockLine，仍沿用原评测范围。

## 环境与启动

复用 `npu-detection-cann850-py311-torch271`，CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Ultralytics 8.4.0。按 `requirements.txt` 核验了全部实装版本。推理使用本地 YOLOv8 PyTorch 权重和标准算子，模型路径无需 CUDA 编译扩展、ONNX Runtime 或 NVIDIA 依赖包。环境映射见 `../../environment/model_environment.csv`。

从模型目录执行。默认数据集父目录为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--stockmarket-pattern-detection-yolov8/result/run_smoke

python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--stockmarket-pattern-detection-yolov8/result/run_910b_001
```

复跑应选新的输出目录。已核对冒烟与全量的参数和目录隔离，全量评测结果见下文。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-foduucom-stockmarket-pattern-detection-yolov8-py311}"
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
## 本轮文件改动

- `inference/native/run_model.py` 恢复原验证流程中的类别别名映射，修复恢复数据后触发的 `NameError: mapped_names`。保留原生标注文件输出。统一评测和原生评测的完成状态均保存 NPU 同步前向时间与峰值显存。
- `inference/output_format/detection_inventory.json` 显式绑定逐次推理生成的同目录标注，统一评测按完成的图像 ID 取冒烟子集。
- `inference/environment.json`、`delivery_status.json` 和 `../../environment/model_environment.csv` 登记已通过十图冒烟的状态。沿用已有 `inference.py`、`inference/entrypoint.json`、`inference/native/npu_runtime.py`、`inference/native/npu_predictor.py` 和 `requirements.txt` 的单设备 NPU 路径及依赖清单。

保持原先的 RGB 解码、Ultralytics letterbox、640 输入、FP32、置信度 0.001、NMS IoU 0.7、max_det 300、类别匹配、原图 xywh 输出和 CPU COCO 评测。NPU 输入的 NMS 委托原 torchvision CPU 算法，保留索引传回 NPU。空输入、相同分数和 IoU 等于阈值的固定输入结果与 CPU 参考一致。

## 验证结果

固定种子 27 的 640×640 FP32 输入，CPU 与 910B 原始前向的框坐标与类别得分最大绝对差分别为 `2.441e-4` 和 `1.273e-10`。十图 ID 为 `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`，共输出 99 个框。历史 A100 全量产物取同样十图，标注逐项一致，使用同一 `evaluate.py` 复算。

| 指标 | A100 同样本 | 910B |
| --- | ---: | ---: |
| COCO bbox AP | 44.598385% | 44.598385% |
| AP50 | 68.955896% | 68.955896% |
| AR100 | 63.0000% | 63.0000% |
| 十次同步模型前向 | 0.0948 s | 0.1012 s |

耗时取 A100 原独立十图进程及 910B 十图冒烟的模型前向。两端均排除单独预热、预处理、NMS 和评测。该数字的范围是十图。

[推理状态](result/run_smoke/inference_output.json) · [统一评测](result/run_smoke/evaluation_summary.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 159 张图像。AP 48.8409%、AP50 64.6593%、AP75 60.3066%、AR100 65.4661%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
