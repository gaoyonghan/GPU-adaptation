# foduucom--plant-leaf-detection-and-classification 昇腾 910B 适配

旧入口加载到共享环境的 Ultralytics 8.4.0，缺少检查点所需的 `ultralytics.yolo` 模块。此次复用独立的 8.0.43 依赖目录，已完成 Ascend 910B2C 的固定十图冒烟和 CPU 评测。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实测 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。程序在导入前将同级 `npu-ultralytics8043` 放到模块搜索路径首位。该目录包含 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28，可通过 `LEGACY_ULTRALYTICS_ROOT` 指向其他安装位置。

在本模型目录执行以下命令。复跑时为冒烟指定新的空路径，已有 `result/run_smoke` 保留本次结果。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/result/run_smoke
```

全量使用下列独立目录。237 图的全量评测结果见下文。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--plant-leaf-detection-and-classification/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-ultralytics8043.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-foduucom-plant-leaf-detection-and-classification-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-ultralytics8043.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-ultralytics8043.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 实际修改

- `inference.py`、`inference/entrypoint.json` 和 `inference/native/run_m34_native.sh` 使用 `npu:0` 调用本模型入口，按阶段使用独立目录，并拒绝覆盖已有运行。
- `inference/native/run_m34_native.py` 从原 PlantDoc TEST 清单读取样本和校验输入摘要，冒烟选择清单前十图。保留 checkpoint、640 像素输入、FP32、矩形预处理、置信度 0.001、NMS IoU 0.7、每图上限 300 和旧版验证器。记录实际完成的图和同步前向耗时，并通过原有标注转换生成统一评测输入。
- `inference/native/npu_legacy.py` 和 `inference/native/npu_runtime.py` 固定 Ascend 设备并同步计时。遇到 NPU 张量上的 torchvision NMS 时，调用同一 torchvision 算子的 CPU 实现，再将索引移回 NPU。
- `inference/local_paths.json` 移除了活动入口的旧模板绑定，避免恢复旧设备配置。`requirements.txt` 和 `inference/environment.json` 记录昇腾依赖，已更新共享环境清单和模型映射。`README.md` 与 `delivery_status.json` 已更新运行目录和验证状态。

## 验证结果

- 原固定清单包含 237 图、446 个标注框。冒烟图像 ID 为 1–10，16 个标注框，384 条预测。与历史 A100 冒烟的权重、图像和标注核对一致。两端结果由同一 `evaluate.py` 对比，AP 为 **51.1174%**，AP50 为 **63.1463%**，AP75 为 **59.9717%**，三个指标的变化均为 **0.0000 个百分点**。
- 固定张量验证了有重叠框、相同分数、不同分数及空输入的 NMS，返回索引与原 torchvision CPU 算子一致。
- 同图同类预测按最小 xywh 坐标差配对。最大单坐标差 **10.893 px**，第 95 百分位 **0.323 px**。最大置信度差 **0.00113**。
- 910B 十次同步前向合计 **44.970 ms**，平均 **4.497 ms/图**。历史 A100 日志的十条图像前向记录平均 **29.416 ms/图**，已排除两条模型初始化阶段的调用记录。两次使用的 PyTorch 版本和计时钩子不同，这组耗时用于记录各自的冒烟表现。
- 本次预测、指标和状态在 `result/run_smoke/`。旧失败状态保存在 `result/run_smoke_pre_retry_failed/`。冒烟生成的标签缓存已清理。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 237 张图像。AP 32.5767%、AP50 40.2194%、AP75 37.6764%、AR100 62.5906%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

与 A100 历史全量同为 237 图、446 个标注框。按图像、类别和框内容核对，标注一致。AP、AP50、AP75 分别增加 0.0184、0.0211、0.0234 个百分点，AR100 相同。910B 和 A100 的图像前向记录平均分别为 14.099 和 11.209 ms/图。两端使用不同版本的 PyTorch 和计时钩子。
