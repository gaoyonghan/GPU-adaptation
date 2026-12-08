# IDEA-Research/grounding-dino-base 昇腾 910B 适配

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
python ../../../evaluate.py --run-dir gaoyonghan/models/IDEA-Research--grounding-dino-base/result/run_smoke
```

新推理要求独立的结果目录。复跑时把两条命令中的 `run_smoke` 同时改为新的名称。

后续全量使用独立的目录，以下命令已核对路径与参数。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/IDEA-Research--grounding-dino-base/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-idea-research-grounding-dino-base-py311}"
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
- `inference/native/run_model.py` 固定使用 Grounding DINO。保留快速预处理、按 ID 排序选择 COCO val2017、80 类文本、token positive map 和全局前 300 个框类对。
- `inference/native/npu_runtime.py` 初始化 NPU，关闭 HF32，并同步设备后计时。Transformers 4.50.0 的本地 Grounding DINO 使用普通 PyTorch 多尺度可变形注意力，包含双线性 `grid_sample`。入口显式设置 `disable_custom_kernels=True`，十图的原整模型及后处理在 NPU 上通过。两段使用 Python 3.12 字符串语法的提示改成了 Python 3.11 可解析的写法。
- `inference/local_paths.json` 去掉指向已迁移入口的路径重写项。删除旧 CUDA 环境安装脚本和对应模板。历史结果、溯源资料与随模型交付的上游源码供审计参考。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实测依赖。`README.md` 和 `delivery_status.json` 更新推理入口与冒烟状态。布局沿用 `gaoyonghan/models/<model>/` 与 `gaoyonghan/environment/`。 [参考仓库](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 固定输入和冒烟结果

本地权重目录缺少 Hugging Face revision 元数据，历史 A100 状态也只有文件名和大小。两端记录均指向等大小的 `model.safetensors`。当前文件的 SHA-256 为 `5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21`，历史 A100 记录缺少可直接核对的 SHA-256。

COCO 2017 val 的固定十图 ID 为 `139, 285, 632, 724, 776, 785, 802, 872, 885, 1000`。A100 基线来自历史 `result/full_20261121_092030_2cb937` 中相同图片的预测。核对标注后，使用同一 `evaluate.py` 的 CPU COCO bbox 评分逻辑复算 A100 子集。

| 指标 | A100 同样本 | 910B 同样本 | 差值（百分点） |
| --- | ---: | ---: | ---: |
| AP | 66.1695% | 66.2485% | +0.0790 |
| AP50 | 82.0477% | 81.8289% | -0.2188 |
| AR100 | 80.1217% | 80.7739% | +0.6522 |

预测框数（A100 / 910B）为 3000 / 3000。同图同类按最大总 IoU 一对一匹配，2680 对达到 IoU ≥ 0.90。每框坐标分量最大绝对差的 P95 / 最大值为 2.975 / 46.07 px。分数绝对差的 P95 / 最大值为 0.006205 / 0.08892。

十次同步推理前向，包括首张的初始化开销。A100 为 7.3679 s，910B 为 3.5676 s，时长比 0.484。 这些数据来自固定十图，计时不含预处理、后处理与统一评测。

[推理状态](result/run_smoke/inference_output.json) · [评分结果](result/run_smoke/evaluation_summary.json) · [固定输入对比](result/run_smoke/fixed_input_comparison.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 5000 张图像。AP 56.8933%、AP50 74.2471%、AP75 62.5578%、AR100 77.4900%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)
