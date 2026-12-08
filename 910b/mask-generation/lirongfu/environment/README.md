# 掩码生成环境 · 昇腾 910B

[模型索引](../README.md) · [掩码任务](../../README.md) · [模型环境映射](model_environment.csv)

## 复用已有环境

本轮 13 个模型使用 mask-pytorch-npu，基于 shared/npu-m05-feature4 的 Python 安装。整体换挂载时保留 env/ 内的相对布局，并修改 PROJECT_ROOT。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env"
ENV_DIR="$ENV_ROOT/mask-generation/mask-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
python -B -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

现有主要版本为 Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu、Transformers 4.51.3 和 NumPy 2.2.6。MedSAM 使用 SimpleITK 读取 NIfTI。CANN 需与宿主驱动兼容，已有环境使用 8.5.0。激活后仍需按模型页检查实际推理和评分。

## 可选：新建环境

使用 Python 3.11 和匹配目标架构、Python、框架与 CANN 的 wheel。MASK_WHEELHOUSE 包含 requirements-910b.txt 及其传递依赖。选择新的环境目录，避免覆盖现有环境。已有运行记录不代表已在干净容器验证了完整重建流程。

```bash
source "$CANN_ENV"
: "${MASK_WHEELHOUSE:?请指定包含所需 wheel 的目录}"
NEW_ENV_DIR="${NEW_ENV_DIR:-$HOME/.venvs/mask-pytorch-npu}"
python3.11 -m venv "$NEW_ENV_DIR"
source "$NEW_ENV_DIR/bin/activate"
python -m pip install --no-index --find-links "$MASK_WHEELHOUSE" \
  -r "$PROJECT_ROOT/mask-generation/lirongfu/environment/requirements-910b.txt"
python -m pip check
python -B -c 'import torch, torch_npu; print(torch.ones(1, device="npu:0").item())'
```

## 依赖检查说明

依赖清单包含现场环境中的附加包，不是这 13 个模型经过干净安装验证的最小依赖锁。已有环境的 pip check 报告以下内容，应分别解释：

- CANN 注入的 op-compile-tool 元数据将 getopt、inspect、multiprocessing 写为分发包依赖；它们实际是 Python 标准库模块。
- onnxruntime-cann 缺少 flatbuffers 和 protobuf，这是分发包依赖缺失，不属于标准库误报。离线重建应备齐传递依赖。13 个目标模型走 PyTorch 后端，不能将此问题直接等同于它们推理失败，也不能将当前 pip check 标为已通过。

模型页直接加载 CANN 和已有 venv，不需要 Node.js 或旧环境恢复辅助脚本。离线和线程设置在模型命令中明确提供。
