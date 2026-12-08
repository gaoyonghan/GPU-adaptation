# foduucom/table-detection-and-extraction 昇腾 910B 适配

已在 Ascend 910B2C 的 npu:0 完成冒烟和全量推理。TableBorderNet 的 test 与 valid 划分分别运行，统一 CPU 评测使用项目 evaluate.py。

## 环境与命令

复用 npu-detection-cann850-py311-torch271，实测 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。依赖清单写入 requirements.txt，模型映射位于 ../../environment/model_environment.csv。

从模型目录执行：

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

    source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
    source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

    python inference.py --phase smoke --output-root result/run_smoke_002
    python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--table-detection-and-extraction/result/run_smoke_002

    python inference.py --phase full --output-root result/run_910b_002
    python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--table-detection-and-extraction/result/run_910b_002

现有目录会被拒绝覆盖，请使用新目录名。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-foduucom-table-detection-and-extraction-py311}"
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

固定 npu:0、相对路径、独立结果目录、FP32 推理和同步计时。保留原 Ultralytics 验证器、640 输入、置信度 0.001、IoU 0.7、类别映射、数据划分和 CPU 评测。valid ZIP 只在运行目录临时解包。NMS 在 CPU 执行后将索引返回 NPU。CUDA 入口和 CUDA 专用依赖已从公开路径移除。

## 验证结果

冒烟结果 result/run_smoke 包含两个独立分支：

| 划分 | 图像数 | AP | AP50 | AP75 | AR100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test | 10 | 96.6011% | 100.0000% | 100.0000% | 97.0000% |
| valid | 10 | 83.2682% | 89.7030% | 89.7030% | 89.1667% |

全量结果 result/run_910b_001：

| 划分 | 图像数 | AP | AP50 | AP75 | AR100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test | 34 | 96.0300% | 99.2340% | 99.2340% | 97.0732% |
| valid | 70 | 92.3541% | 95.9220% | 95.4925% | 95.9757% |

统一评测汇总位于 result/run_910b_001/evaluation_summary.json.
