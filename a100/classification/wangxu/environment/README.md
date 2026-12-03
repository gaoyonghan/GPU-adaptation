# 王旭的 A100 图像分类环境

31 个模型共用 pip 环境 `wangxu-a100`。依赖见 [wangxu_a100.txt](wangxu_a100.txt)。
逐模型的目录、环境、Python 版本、GPU/CUDA 和限制见 [model_environment.csv](model_environment.csv)。
表中 `model_dir` 是相对于 A100 平台根目录的路径。

实际核验环境为 Python 3.12.3，NVIDIA A100-SXM4-40GB | CUDA 12.9 | PyTorch 2.8.0a0+5228986c39.nv25.06。

## 新实例恢复与激活

用与实验兼容的 NVIDIA A100 基础镜像启动实例，将 `shenligong` 挂载到 `/data`。

```bash
source /data/wangxu-a100-runtime/activate.sh &&
cd '/data/model inference for GPU adaptation'
```

看到 `A100 ready` 即可运行模型。脚本从桶中恢复已校验的环境快照。
在已恢复环境的实例上，也可以直接激活本地环境：

```bash
source /workspace/.venvs/wangxu-a100/bin/activate
```

## 从依赖清单创建环境

快照不可用时，在与正式实验匹配的 NVIDIA 基础镜像上重建。
基础镜像须提供依赖清单固定的 NVIDIA 版 PyTorch 和 torchvision。
虚拟环境通过 `--system-site-packages` 继承这些包。

```bash
cd '/data/model inference for GPU adaptation'
python3 -B -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
python3 -m venv --system-site-packages /workspace/.venvs/wangxu-a100
source /workspace/.venvs/wangxu-a100/bin/activate
python -m pip install -r classification/wangxu/environment/wangxu_a100.txt
python -B -c 'import torch, transformers; print(torch.cuda.get_device_name(0), torch.version.cuda, transformers.__version__); print((torch.ones(1, device="cuda:0") + 1).item())'
```

## 运行模型

从 A100 平台根目录执行。以 ResNet-18 为例：

```bash
model='classification/wangxu/models/microsoft_resnet-18'
run="$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --device 0 --output-dir "$run" &&
python -B classification/evaluate.py --run-dir "$run"
```

数据、权重和运行参数见各模型 README 中的 A100 运行说明。
JoyTag 和两版 Camie 在各自的推理入口内完成多标签评分。
新增模型接入前须同步更新经核验的依赖清单和逐模型环境映射。
