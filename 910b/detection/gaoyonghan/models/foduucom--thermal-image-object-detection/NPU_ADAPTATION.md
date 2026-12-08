# foduucom/thermal-image-object-detection 昇腾 910B 适配

已在 Ascend 910B2C 的 npu:0 完成 FLIR thermal validation 八类评测。冒烟和全量均使用统一 CPU evaluate.py，全量覆盖 1,144 张图像。

## 环境与命令

复用带旧版 Ultralytics overlay 的 npu-detection-cann850-py311-torch271，实测 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。入口加载 overlays/npu-ultralytics8043 中的 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28。映射位于 ../../environment/model_environment.csv。

从模型目录执行：

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

    source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
    source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

    python inference.py --phase smoke --output-root result/run_smoke_002
    python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--thermal-image-object-detection/result/run_smoke_002

    python inference.py --phase full --output-root result/run_910b_003
    python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--thermal-image-object-detection/result/run_910b_003

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-ultralytics8043.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-foduucom-thermal-image-object-detection-py311}"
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

固定 npu:0、相对数据路径、独立结果目录、FP32 和同步计时。保留原 FLIR 标签转换、八个 GT 类、14 个模型输出类、640 输入、置信度 0.001、IoU 0.7 和原生 CPU 评测。旧版 Ultralytics 的 NMS 在 CPU 执行以规避 NPU aclnnSort 错误，再将结果返回 NPU。CUDA 入口和 CUDA 专用依赖已从公开路径移除。

## 验证结果

冒烟 result/run_smoke 覆盖 10 张图，COCO bbox AP 16.7246%，AP50 29.5082%，AP75 16.8592%，AR100 19.8889%。

全量正式结果 result/run_910b_002 覆盖 1,144 张图，COCO bbox AP 10.8544%，AP50 20.4093%，AP75 9.6242%，AR100 15.4406%。历史失败诊断 result/run_910b_001 保留了旧 NMS 在第 77 张图触发 aclnnSort 的证据。

全量同步前向 1,144 次，总计 48.4515 秒，平均约 42.35 毫秒/张。统一评测汇总为 result/run_910b_002/evaluation_summary.json。
