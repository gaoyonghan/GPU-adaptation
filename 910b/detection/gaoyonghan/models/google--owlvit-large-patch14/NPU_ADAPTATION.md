# google--owlvit-large-patch14 昇腾 910B 适配

原 Scenic 08ee9dc4 入口固定 JAX 0.4.23、`jaxlib==0.4.23+cuda12.cudnn89` 和 XLA GPU。已核对 910B 环境、CANN 8.5.0 安装目录及公开包源，未找到与该入口兼容的 Ascend JAX 后端。改用通过原固定十图验证的 PyTorch/Ascend 实现。

## 环境与运行

复用 `npu-detection-cann850-py311-torch271`。实测 Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Transformers 4.50.0。沿用 TensorFlow CPU 2.15.1 和 TFDS 4.9.4 处理原评测输入。按 Python 3.11 的 TensorFlow Metadata 1.15.0 依赖要求，选择 protobuf 4.25.9。预处理包安装在同级 `npu-owlvit-scenic-cpu-preprocess`，Python 进程自动加载。可用 `OWL_SCENIC_PREPROCESS_ROOT` 覆盖该位置。安装包与模型映射分别登记在共享环境的 `wheels/owlvit-scenic-cpu-preprocess/` 和项目的 `environment/`。

在本模型目录执行以下命令。复跑时为冒烟指定新的空路径。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/google--owlvit-large-patch14/result/run_smoke
```

全量使用独立目录。本次核对了 32 个 LVIS TFDS 验证分片和 19,809 图的元数据计数，全量复跑使用下方独立目录。

```bash
python inference.py --phase full --output-root result/run_910b_002
python ../../../evaluate.py --run-dir gaoyonghan/models/google--owlvit-large-patch14/result/run_910b_002
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-owlvit-scenic-cpu-preprocess.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-google-owlvit-large-patch14-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-owlvit-scenic-cpu-preprocess.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-owlvit-scenic-cpu-preprocess.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 实际修改

- `inference.py`、`inference/entrypoint.json` 和 `inference/native/run_official.sh` 固定使用 `npu:0`，拒绝覆盖已有运行。移除原 GPU 启动、安装脚本（`scenic_predict.py`、`launch_official_evaluator.py`、`setup_env.sh`），并在 `inference/local_paths.json` 中移除旧启动模板绑定。
- `inference/native/run_model.py` 从原 TFDS LVIS 1.3.0 读取图像顺序、类别及尺寸，保留 Scenic 的 JPEG 解码、840×840 抗锯齿双线性缩放、0.5 右下填充和 CLIP 归一化。保留七个文本模板、16 个 token 的截断和补零、先平均 logits 再 sigmoid、全局前 300 个检测及原类别和框坐标规则。
- 按权重转换报告核对原权重摘要和 603 个张量的无误差往返转换记录。模型用原 Scenic 的 12 个文本注意力头、合并类别 token 的 LayerNorm epsilon 和框头近似 GELU，在 `npu:0` 做 FP32 前向。保留 COCO xywh 预测、原 LVIS 标注及项目 CPU `evaluate.py` 评分流程。
- `requirements.txt`、`inference/environment.json` 及共享环境清单登记实测依赖，移除运行所需依赖中的 JAX、Flax 和 NVIDIA 包。`README.md` 与 `delivery_status.json` 更新运行目录及验证状态。

## 验证结果

- 原 Scenic CLIP BPE 词表摘要通过核对。用 1,203 类 × 7 个模板对比 tokenizer，8,421 条提示词的 token 序列完全一致。
- 顺序与 A100 历史 `validation[:10]` 一致，统一评测标注相同。910B 和 A100 均输出 2,992 条预测，每图首位类别一致，首位框 IoU 最低 0.99498。按图像和类别做最大总 IoU 一对一匹配，2,973 条达到 IoU ≥0.90，另 19 条未达到该条件。匹配框单坐标最大绝对差的第 95 百分位为 0.894 px，最大 15.985 px。匹配置信度差的第 95 百分位为 0.003045，最大 0.161132。两次独立 NPU 十图执行生成的原始预测一致。
- 同一 `evaluate.py` 复评固定十图，910B AP **50.1619%**、AP50 **73.5800%**、AP75 **46.2993%**。相对 Scenic A100 分别变化 **+0.0055、−0.0029、+0.0015 个百分点**。这是项目的 COCO bbox 指标。
- 910B 同步图像前向和检测头共 **2.190 s / 10 图**，平均 **219.0 ms/图**，含首图，计时范围从图像编码至 sigmoid。历史 Scenic 冒烟未找到同口径计时。
- 预测、指标和状态保存在 `result/run_smoke/`。

## 全量运行调整

原实现为选全局前 300 个候选对全部分数排序。全量运行中改为先定位第 300 位分数阈值，只排序高于阈值的候选，同分时沿用原索引顺序。用固定张量核对随机分数、边界同分、全同分、空值和非有限值，输出索引与原稳定排序一致。首轮全量在处理约 1,400 图后停止，复跑从本页激活命令开始，使用新的结果目录。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_002`。

覆盖 19809 张图像。AP 9.7363%、AP50 13.7072%、AP75 10.6629%、AR100 46.0879%。

[统一评测汇总](result/run_910b_002/evaluation_summary.json)

与历史 A100 全量标注、样本数和 COCO bbox 口径一致，AP 从 9.7706% 变为 9.7363%，差异 −0.0342 个百分点。19,809 次 NPU 同步图像前向和检测头合计 5,118.504 秒，平均 258.39 ms/图。历史 A100 记录中缺少同口径计时。
