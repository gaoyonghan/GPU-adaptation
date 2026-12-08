# google--owlv2-large-patch14-ensemble 昇腾 910B 适配

适配状态为已完成。推理入口固定使用 `npu:0` 和 FP32，冒烟与全量结果均已生成并通过统一 CPU 评测。

## 环境与数据

- 环境为 `npu-detection-cann850-py311-torch271`，对应 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。
- 依赖清单在 `requirements.txt`，共享环境清单在 `../../environment/npu-detection-cann850-py311-torch271.txt`，模型映射在 `../../environment/model_environment.csv`。
- 数据集使用相对目录 `../../../../dataset`。LVIS v1 val 标注为 `lvis_v1_val/lvis_v1_val.json.zip`，图像使用 `COCO2017/train2017.zip` 和 `COCO2017/val2017.zip`。冒烟阶段使用已准备的 `lvis_v1_val/train2017_smoke10.zip`，全量阶段使用完整 train2017 压缩包。
- LVIS v1 val 范围为 19,809 张图、244,707 个标注、1,203 类。`evaluate.py` 产出的是项目统一的 COCO bbox 指标，原生评测包的 CPU 评分逻辑仍保留在结果 bundle 中。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-google-owlv2-large-patch14-ensemble-py311}"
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
## 910B 推理与评测

在模型目录执行：

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

# 使用新的独立目录，避免覆盖已归档结果
python inference.py --phase smoke --output-root result/run_smoke_002
python ../../../evaluate.py --run-dir gaoyonghan/models/google--owlv2-large-patch14-ensemble/result/run_smoke_002

python inference.py --phase full --output-root result/run_910b_002
python ../../../evaluate.py --run-dir gaoyonghan/models/google--owlv2-large-patch14-ensemble/result/run_910b_002
```

已验证的结果保存在 `result/run_smoke` 和 `result/run_910b_001`。两个阶段分别包含独立的推理输出、预测文件、指标文件和状态文件。重新运行时应继续使用新的目录名。

## 实际修改

- `inference/native/run_model.py` 固定单设备 `npu:0`，参数只接受 `npu:0` 与 `float32`，保留原图像预处理、七模板提示词集成、top-300 后处理和输出格式，并修复 Python 3.11 下的 f-string 语法问题。
- `inference/native/npu_runtime.py` 使用 `torch.npu.synchronize(0)` 包围模型 forward，记录包含首调用的同步 NPU 计时和峰值显存。
- `requirements.txt` 整理为 CANN 8.5.0、PyTorch CPU 基础包和 `torch-npu` 兼容依赖，删除 CUDA wheel 依赖。
- `../../environment/model_environment.csv` 登记本模型与共享 NPU 环境的映射。
- 数据准备阶段从现有 Scenic TFDS 记录补齐冒烟所需的 8 张 train2017 JPEG，并写入 `../../../../dataset/lvis_v1_val/train2017_smoke10.zip`。val2017 图像与 COCO 压缩包逐字节匹配。

## 验证结果

### 冒烟测试

固定 10 张图在 `result/run_smoke` 完成 `npu:0` 推理，并由 `../../evaluate.py` 完成 CPU COCO bbox 评测。

| 指标 | NPU | 历史 A100 同图 | 差值 |
| --- | ---: | ---: | ---: |
| AP | 59.2330% | 59.1580% | +0.0750 个百分点 |
| AP50 | 77.9812% | 未记录 | - |
| AP75 | 64.6575% | 未记录 | - |
| AR100 | 70.9993% | 未记录 | - |

NPU 同步模型调用耗时为 5.0697 秒，模型调用数为 10，计时文件为 `result/run_smoke/*/timing.json`。

### 全量测试

`result/run_910b_001` 已完成 19,809 张图的 `npu:0` 推理，状态文件为 `result/run_910b_001/inference_output.json`。

| 指标 | 结果 |
| --- | ---: |
| AP | 17.3376% |
| AP50 | 23.2210% |
| AP75 | 19.1048% |
| AR100 | 59.3394% |

NPU 同步模型调用耗时为 9471.7891 秒，平均 478.14 ms/图，调用数为 19,809。统一评测汇总见 [`result/run_910b_001/evaluation_summary.json`](result/run_910b_001/evaluation_summary.json)。交付状态见 `delivery_status.json`，状态为 `npu_full_evaluation_passed`。
