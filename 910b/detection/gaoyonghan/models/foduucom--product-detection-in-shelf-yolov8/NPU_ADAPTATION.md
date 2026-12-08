# foduucom/product-detection-in-shelf-yolov8 昇腾 910B 适配

已在 Ascend 910B2C 的 `npu:0` 上验证 SKU110K_fixed 公开测试集。历史冒烟运行 `result/run_smoke` 覆盖 10 张图。修复 NMS 后，2026-12-05 的全量运行 `result/run_910b_002` 完成 2,936 张图的推理和统一 CPU 评测。

## 环境与数据

复用 `npu-detection-cann850-py311-torch271`，使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。模型入口自动加载共享环境的 `overlays/npu-ultralytics8043`，其中安装了 Ultralytics 8.0.43 和 ultralyticsplus 0.0.28。自定义安装位置可通过 `LEGACY_ULTRALYTICS_ROOT` 指定。[模型依赖](requirements.txt) · [共享环境清单](../../environment/npu-detection-ultralytics8043.txt) · [模型映射](../../environment/model_environment.csv)

模型默认从 `weights/foduucom/product-detection-in-shelf-yolov8/best.pt` 加载权重，并读取 `../../../../dataset/prepared/sku110k_test/` 下的图像和 `annotations_test.csv`。数据目录另有部署位置时，将 `MODEL_DATASET_ROOT` 指向包含 `prepared/` 的数据集父目录。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-ultralytics8043.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-foduucom-product-detection-in-shelf-yolov8-py311}"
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
## 激活环境与运行

以下命令在模型目录运行。现有服务器上的环境可直接激活。复制或移动过 Python 环境时，先按共享环境文档执行一次路径初始化。[环境迁移说明](../../environment/README.md#迁移环境)

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
```

复跑时，冒烟与全量各用一个新目录。以下评测命令调用 `../../evaluate.py`，其相对 `--run-dir` 从 `detection/` 解析。

```bash
python inference.py --phase smoke --output-root result/run_smoke_002 &&
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/result/run_smoke_002
```

```bash
python inference.py --phase full --output-root result/run_910b_003 &&
python ../../../evaluate.py --run-dir gaoyonghan/models/foduucom--product-detection-in-shelf-yolov8/result/run_910b_003
```

## 实际修改

- `inference.py`、`inference/entrypoint.json` 和 `inference/local_paths.json` 将推理设备固定为 `npu:0`，按模型目录解析输入路径，并拒绝覆盖已有推理目录。
- `inference/native/run_m54_sku_official.py` 及其启动脚本保留原 JPEG 解码、640 输入尺寸、置信度阈值 0.001、NMS IoU 阈值 0.7 和每图最多 1,000 个检测框。原挑战评分继续在 CPU 上执行，并保留 CSV 与 JSONL 预测。
- `inference/native/npu_runtime.py` 设置 FP32 并同步记录前向耗时。首轮全量在完成 77 张图后，旧版 Ultralytics 对步长不连续的分数列排序时触发 `aclnnSort`，报告 `Dst tensor size:4 is less than src tensor size:24`。`inference/native/npu_legacy.py` 将原版 `non_max_suppression` 整段放到 CPU 执行，保持原置信度筛选、排序、NMS 和检测上限，再将结果传回 NPU。固定张量测试覆盖空结果、多标签和 1、4、24、1,000、8,400 个候选，输出与直接执行同一 CPU 实现逐元素一致。[首轮全量诊断](result/run_910b_001/inference_output.json)
- `inference/output_format/prepare_detection.py` 从配置的数据集父目录定位 SKU110K 原始 CSV，以文件哈希和所选样本的 CSV 行校验冒烟标注，供统一评测使用。

## 验证结果

| 评测口径 | 历史冒烟（10 张） | 修复后全量（2,936 张） | 历史 A100 全量（2,936 张） |
| --- | ---: | ---: | ---: |
| 项目 COCO bbox AP | 10.4643% | 8.6015% | 8.6016% |
| 项目 COCO bbox AP50 | 27.8532% | 22.3633% | 22.3640% |
| 项目 COCO bbox AP75 | 6.3779% | 4.8162% | 4.8164% |
| 项目 COCO bbox AR100 | 16.0000% | 14.3208% | 14.3240% |
| SKU110K 原挑战 AP | 11.9159% | 9.8055% | 9.8055% |

历史 A100 同十图用统一评测器复算的 COCO bbox AP 为 10.4155%，910B 冒烟高约 0.0488 个百分点。两次全量运行的检查点、源标注 CSV 和 COCO 标注文件哈希一致。原挑战使用含端点的像素 IoU 和 VOC 积分 AP，项目评测使用 COCO bbox 规则。[冒烟评测](result/run_smoke/evaluation_summary.json) · [910B 全量评测](result/run_910b_002/evaluation_summary.json) · [A100 全量评测](result/full_20261121_092030_2cb937/evaluation_summary.json)

910B 全量共记录 2,936 次同步前向，总计 34.3958 秒，平均 11.72 毫秒/张。计时包含首次模型调用，范围限于前向。[全量计时](result/run_910b_002/m054/full/run_20261205_085212_633440/timing.json)
