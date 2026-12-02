# 王旭的分类模型运行环境

七个 S5000 分类模型共用 `wangxu_musa`。依赖见 `wangxu_musa.yml`，模型映射见 `model_environment.csv`。

## 创建环境

从仓库根目录执行。重建需要与清单匹配的 MUSA 驱动、SDK 和 pip 包来源。如果 MUSA 包通过离线 wheel 提供，先将 `PIP_FIND_LINKS` 指向实际的 wheel 目录。

    conda env create --name wangxu_musa_repro --file classification/wangxu/environment/wangxu_musa.yml

在已有 `wangxu_musa` 的 S5000 上，也可以直接克隆。

    conda create --name wangxu_musa_repro --clone wangxu_musa

## 激活环境

    source /home/ecs-user/workspace/shared/miniconda3/etc/profile.d/conda.sh
    conda activate wangxu_musa
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUSA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

使用新建环境时，将激活命令中的名称换成 `wangxu_musa_repro`。

## 运行模型

模型迁移并接好新版入口后，从仓库根目录运行，例如：

    python -B classification/wangxu/models/apple_mobilevit-small/inference.py

权重、数据和运行参数见对应模型的 README，产物写入该模型的 `result/`。

## 验证状态

现有 `wangxu_musa` 已通过 MUSA FP32 运算检查。由 YAML 重建环境仍需实测。

## MUSA wheel 安装源

从摩尔线程官方索引 `https://dl.mthreads.com/repo/api/pypi/pypi/simple`
下载 Python 3.10、Linux x86-64 对应的 `torch` 和 `torch-musa`
`2.11.0.post2+musa5.2.0` wheel。重建前将 `PIP_FIND_LINKS`
设为保存这两个 wheel 的本地目录，再按上面的 YAML 创建命令执行。


## MobileNetV3-Small 依赖

此模型共用 `wangxu_musa.yml`，新增 `timm==1.0.22` 和 `torchvision==0.26.0.post2+musa5.2.0`。重建前，从上文的摩尔线程官方索引将对应的 Python 3.10 / Linux x86-64 `torchvision` wheel 与 `torch`、`torch-musa` wheel 放入同一个 `PIP_FIND_LINKS` 目录。`timm` 由常规 pip 安装源提供。


## MambaVision 依赖

本模型共用 `wangxu_musa.yml`，正式运行使用 `einops==0.8.1`。Selective scan 由模型目录内的 PyTorch/MUSA 递推实现提供。

<!-- a100-vit-runtime:start -->

## A100 图像分类 共享环境

已安装的试跑环境可通过 `source /workspace/.venvs/wangxu-a100/bin/activate` 激活。
如果需要在新实例恢复，从仓库根目录执行以下命令。

```bash
python3 -m venv /workspace/.venvs/wangxu-a100
source /workspace/.venvs/wangxu-a100/bin/activate
python -m pip install -r classification/wangxu/environment/wangxu_a100.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

推理入口为 `classification/wangxu/models/<model>/inference.py`，公共评分入口为
`classification/evaluate.py`。模型 README 包含运行命令和输出说明。
<!-- a100-vit-runtime:end -->
