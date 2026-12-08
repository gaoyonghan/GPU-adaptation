# 昇腾 910B 适配

本阶段通过原 Signature Detection 测试集的 10 张冒烟推理和 CPU COCO bbox 评测。测试集为 `signature_test/full/test-00000-of-00001.parquet`，含 419 张图和 467 条标注。Parquet 解码得到的标注摘要与历史 A100 结果一致。全量 419 张推理及评分待执行。

## 实际改动

- `inference.py` 和 `inference/entrypoint.json` 将公开推理入口接到单模型 `npu:0` 路径，校验冒烟与全量的样本数量，创建独立运行目录并调用原标准化输出流程。运行目录已存在时拒绝覆盖。
- `inference/native/run_model.py` 复用原 Parquet 图像解码、样本顺序、标注转换、标签映射和逐图预测 JSONL，保存选中样本的标注、处理状态和逐图前向时间。CPU COCO AP/AR 统一由 `evaluate.py` 计算。
- `inference/native/npu_predictor.py` 使用官方 PyTorch 权重执行 FP32 前向。输入和模型参数检查为 `npu:0`，卷积和矩阵乘法关闭 HF32，前向计时前后同步 NPU。沿用 Ultralytics 动态矩形 letterbox、640 输入尺寸、置信度阈值 0.001、NMS IoU 0.7、每图最多 300 个检测框及原图坐标恢复。通过 PrivateUse1 将 torchvision NMS 在 NPU 上的内核替换为 `torch_npu.npu_nms_v4`，沿用上游候选筛选和排序。该执行路径无需自编译扩展。
- `inference/native/models.json` 将运行权重指向官方 `yolov8s.pt`，记录并校验 SHA-256 `789580c242ac6f2543b4c09f083ca8c4ef6f1c598359bd2395febfcbcce99363`，与同目录内发布版本子目录的权重哈希一致。`inference/local_paths.json` 移除运行脚本和清单的旧模板覆盖条目。
- `requirements.txt` 和 `inference/environment.json` 记录 NPU 推理、Parquet 读取及 CPU COCO 评分的直接依赖。当前入口不加载 ONNX Runtime、TensorRT 或 CUDA 扩展。`../../environment/model_environment.csv` 登记复用环境，共享清单引用该模型的依赖。`README.md` 更新运行说明。
- 原 ONNX 权重用 ONNX Runtime CANN 1.23.2 在 NPU 0 上运行固定 FP32 `1×3×640×640` 输入时，CANN EP 在 `aclgrphParseONNXFromMem` 返回 `GRAPH_FAILED`。首次入口诊断还发现旧清单会让 Ultralytics 选到 ONNX CPU EP，现通过仅接受 `.pt` 和校验官方权重哈希阻断。下方用历史 ONNX 输出对比官方 PyTorch 路径。

项目层级沿用现有 `gaoyonghan/environment/` 和 `gaoyonghan/models/<model>/`，模型入口、权重及结果目录位于模型根目录。 [上游目录](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification)

## 环境和命令

复用 `env/gaoyonghan/detection/npu-detection-cann850-py311-torch271`。验证环境为 Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Ultralytics 8.4.0。离线依赖检查确认所有条目已安装。

在模型目录激活已有环境。CANN 在本机的初始化脚本如下，其他机器可设置 `ASCEND_SET_ENV`。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
```

依赖已经随 `npu-dxx-detectionx` 和 `npu-detection-cann850-py311-torch271` 两个环境目录交付。迁移时可直接复用这两个目录中的已安装依赖。

小样本复现时使用新的结果目录。

```bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_local
python ../../../evaluate.py --run-dir gaoyonghan/models/tech4humans--yolov8s-signature-detector/result/run_smoke_local
```

全量评测命令待 419 张测试时执行。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/tech4humans--yolov8s-signature-detector/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-tech4humans-yolov8s-signature-detector-py311}"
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
## 验证结果

- `result/run_smoke_910b_003/` 的推理状态与评测汇总均已完成。冒烟按原顺序取测试集前 10 张，按 ID 排序为 40、113、130、201、220、222、289、302、329、382，共 12 条真值，输出 41 个预测框。
- 使用历史 `result/full_20261121_092030_2cb937/` 的 A100 ONNX 预测，在独立临时目录按相同 10 张真值用同一脚本评分。两个运行的 COCO AP、AP50 和 AP75 分别为 71.3128%、98.7270% 和 91.0891%，差值均为 0 个百分点。历史全量产物仅作只读基线。
- 按图像 ID 匹配且最大化框 IoU，41 个框全部一一对应，最低 IoU 为 0.997907，COCO xywh 单分量最大绝对误差为 0.240 px，置信度最大绝对差为 0.000889。
- 对相同样本去掉首条计时后，910B 同步前向中位数为 3.93 ms/图，历史 A100 ONNX 模型调用中位数为 8.47 ms/图。两次记录的后端不同，数值仅反映这组小样本的模型调用，未测端到端或全量吞吐量。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 419 张图像。AP 62.8656%、AP50 93.1369%、AP75 72.7390%、AR100 69.9786%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 -0.0002 个百分点。
