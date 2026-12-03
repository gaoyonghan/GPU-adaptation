# ludongxiao A100 检测

[模型与环境对照表](model_environment.csv)列出每个模型的依赖、输入数据和历史全量验证范围。模型目录有准备权重、运行和评测的命令。历史归档覆盖 32 个模型。各模型 README 记录完整 A100 结果所在的对象存储目录，其中部分模型提供直接从挂载运行并写回的启动脚本。环境文件列出各模型的主要依赖，运行脚本负责准备所需的额外组件。

## 开始前

准备带 NVIDIA 驱动的 Linux x86-64 A100、对应版本的 Python、`venv` 和 `unzip`。YOLO 模型的 OpenCV 还需要系统的 `libGL` 和 `libglib-2.0`。仓库目录和保存结果的磁盘应对运行账号可写。

以下命令从仓库根目录开始。制品由项目方授权提供，包含 `detection/ludongxiao/models/` 和 `dataset/` 的挂载或完整本地副本。将第一条命令中的路径换成拿到的实际目录。可以只获取所选模型的权重及其 README 指定的数据集。

```bash
cd a100
export A100_ARTIFACTS='/your/authorized/artifact-root'
export A100_DATASET_ROOT="$PWD/dataset"
test -d "$A100_ARTIFACTS/detection/ludongxiao/models"
test -d "$A100_ARTIFACTS/dataset"
nvidia-smi -L
```

用到 COCO 2017 时解压共享的两份归档。其他数据集按各模型 README 复制。

```bash
mkdir -p "$A100_DATASET_ROOT/coco2017"
unzip -n "$A100_ARTIFACTS/dataset/COCO2017/val2017.zip" -d "$A100_DATASET_ROOT/coco2017"
unzip -n "$A100_ARTIFACTS/dataset/COCO2017/annotations_trainval2017.zip" \
  annotations/instances_val2017.json -d "$A100_DATASET_ROOT/coco2017"
```

## 创建并激活 CUDA 11.8 环境

将例子中的模型目录名替换为对照表中标为 `cu118` 的任一模型。安装命令以 Python 3.10 为例。每个模型使用自己的版本文件，Torch 与 TorchVision 在安装其余依赖时继续保持所选 CUDA 版本。

```bash
slug=armvectores-yolov8n-handwritten-text-detection
env_dir="$PWD/detection/ludongxiao/environment"
venv="$HOME/.venvs/gpu-adaptation-$slug"
python3.10 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r "$env_dir/$slug.cuda.txt"
python -m pip install -c "$env_dir/$slug.cuda.txt" -r "$env_dir/$slug.txt"
python -m pip check
CUDA_VISIBLE_DEVICES=0 python -c 'import torch, torchvision; assert torch.cuda.is_available(); assert "A100" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)'
```

新开终端时，进入仓库的 `a100/`，重新设置制品和数据路径，然后执行 `source "$HOME/.venvs/gpu-adaptation-<模型目录>/bin/activate"`。

## 创建并激活 NVIDIA PyTorch 25.06 环境

对照表中标为 `ngc-25.06` 的模型使用 [NVIDIA PyTorch 25.06](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-06.html)、Python 3.12 和 CUDA 12.9。在已经配置 NVIDIA Container Toolkit 的主机上，把仓库和授权制品挂入容器。例如从仓库根目录启动。

```bash
docker run --rm -it --gpus all \
  --mount "type=bind,src=$PWD,dst=/repo" \
  --mount "type=bind,src=$A100_ARTIFACTS,dst=/artifacts,readonly" \
  -w /repo/a100 nvcr.io/nvidia/pytorch:25.06-py3 bash
```

以下在容器内执行。将 `slug` 替换成对应模型。需要 Git 和 C 编译工具来构建历史记录中的 COCO API 版本。已有相同 NVIDIA 镜像的云容器可从这一步开始，并将制品和仓库路径设为该容器内的路径。

```bash
export A100_ARTIFACTS=/artifacts
export A100_DATASET_ROOT="$PWD/dataset"
slug=onnx-community-yolov10m
env_dir="$PWD/detection/ludongxiao/environment"
python3 -m venv --system-site-packages "$HOME/.venvs/gpu-adaptation-$slug"
source "$HOME/.venvs/gpu-adaptation-$slug/bin/activate"
python -c 'from importlib.metadata import version; print("torch===" + version("torch")); print("torchvision===" + version("torchvision"))' > "$VIRTUAL_ENV/framework-constraints.txt"
env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT python -m pip install \
  -c "$VIRTUAL_ENV/framework-constraints.txt" -r "$env_dir/$slug.txt"
CUDA_VISIBLE_DEVICES=0 python -c 'import torch, torchvision; assert torch.cuda.is_available(); assert "A100" in torch.cuda.get_device_name(0); assert "nv25.06" in torch.__version__ and torch.version.cuda == "12.9"; print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)'
```

继续所选模型 README 的输入准备和运行步骤。退出容器后，绑定目录内的结果仍保存在主机上的仓库目录。若容器以 `--rm` 启动，下次启动后需重建其中的虚拟环境。
