# 910B 图像特征提取共享环境

[任务说明](../../README.md) · [模型索引](../README.md) · [环境映射](model_environment.csv)

| 环境 | 模型数 | Python | 依赖 |
| --- | ---: | --- | --- |
| npu-m04-feature5 | 23 | 3.10.22 | [安装清单](shared/npu-m04-feature5/requirements-install.txt) |
| npu-m05-feature4 | 56 | 3.11.16 | [安装清单](shared/npu-m05-feature4/requirements-install.txt) |

## 1. 填写路径

先按模型索引或环境映射选择环境。示例以 npu-m05-feature4 为例。更换项目挂载时调整 PROJECT_ROOT，环境单独挂载时调整 ENV_ROOT。CONDA_SH 与 CANN_ENV 指向当前容器实际脚本位置。现有环境使用 CANN 8.5.0。

```bash
PROJECT_ROOT="/data/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"
ENV_ID="npu-m05-feature4"
ENV_DIR="$ENV_ROOT/$ENV_ID"
```

## 2. 激活共享环境

```bash
source "$CONDA_SH" &&
  source "$CANN_ENV" &&
  conda activate "$ENV_DIR"
```

激活后进入对应模型的 README，按其中的参数运行。

## 3. 安装依赖

首次安装时，先准备兼容的昇腾驱动和 CANN Toolkit。从表中选定环境，将 ENV_ID 和 PYTHON_VERSION 设为对应值。使用 GitHub 源码时，将 PROJECT_ROOT 指向包含任务目录的本地检出位置。

```bash
PYTHON_VERSION="3.11.16"
INSTALL_DIR="$HOME/model-envs/$ENV_ID"
MANIFEST="$PROJECT_ROOT/image-feature-extraction/zehong/environment/shared/$ENV_ID/requirements-install.txt"

source "$CONDA_SH" &&
  source "$CANN_ENV" &&
  conda create -y -p "$INSTALL_DIR" "python=$PYTHON_VERSION" pip &&
  conda activate "$INSTALL_DIR" &&
  python -m pip install -r "$MANIFEST" &&
  python -m pip check
```

安装完成后，在模型 README 中将 ENV_DIR 设为 INSTALL_DIR 对应的实际路径，再按模型说明运行。安装清单记录各环境要求的 PyTorch 和 torch-npu 版本。
