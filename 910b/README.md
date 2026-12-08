# 昇腾 910B 模型推理与评测

本目录包含分类、深度估计、目标检测、特征提取、掩码生成和分割的 512 个模型入口。按任务找到模型并阅读其 README，依次选择运行环境、准备权重和数据、运行推理及评分。

| 任务 | 模型数 | 任务入口与环境 |
| --- | ---: | --- |
| 图像分类 | 268 | [任务说明](classification/README.md) · [zehong](classification/zehong/environment/README.md) · [gaoyonghan](classification/gaoyonghan/environment/README.md) · [zhangqiao](classification/zhangqiao/environment/README.md) · [zhouyuyan](classification/zhouyuyan/environment/README.md) |
| 深度估计 | 22 | [任务说明](depth-estimation/README.md) · [zehong 环境](depth-estimation/zehong/environment/README.md) |
| 目标检测 | 60 | [gaoyonghan 任务说明](detection/gaoyonghan/README.md) · [gaoyonghan 环境](detection/gaoyonghan/environment/README.md) |
| 图像特征提取 | 79 | [任务说明](image-feature-extraction/README.md) · [zehong 环境](image-feature-extraction/zehong/environment/README.md) |
| 掩码生成 | 13 | [任务说明](mask-generation/README.md) · [lirongfu 环境](mask-generation/lirongfu/environment/README.md) |
| 图像分割 | 70 | [任务说明](segmentation/README.md) · [qiuchuangxin 环境](segmentation/qiuchuangxin/environment/README.md) |

## 从基础镜像创建环境

项目使用华为 AscendHub 的 910B 基础镜像，版本为 CANN 8.5.0、Ubuntu 22.04、Python 3.11。需要自行部署时，在具备兼容昇腾驱动和固件的宿主机拉取镜像，按华为镜像文档配置容器可见的 NPU 和驱动目录。 [华为 AscendHub CANN 镜像与启动示例](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
```

基础镜像提供 CANN 和容器运行基础。模型的 Python 版本、推理后端及额外依赖以该模型的 README 和负责人目录的 `environment/model_environment.csv` 为准。同机可并存不同的 Python 环境。现有工作容器为 x86_64、Ubuntu 22.04，CANN 初始化脚本位于 `/usr/local/Ascend/cann-8.5.0/set_env.sh`，系统 `python3` 为 3.10.12。模型环境应通过选定环境的解释器启动。

## 云容器快速配置

在云平台新建 910B 容器。在镜像选择页依次选择 **自定义镜像 → ccr-shenligong → 910b_cann8_5_0 → v0_1-20260911T071011Z**。这是当前项目的私有镜像，需要相应访问权限。挂载项目目录、数据和需要复用的环境，启动后先执行 `npu-smi info` 确认设备可见。

项目实例AFS的挂载目录为/data，使用 `/data/lijianxu` 作为共享工作根。若挂载位置不同，按实际位置填写模型文档的项目根、数据根和环境根变量。当前 GitHub 代码根为仓库中的 `910b/`。共享环境和评测资产可以独立挂载。

## 复用或安装模型环境

在模型页确认环境名称，再查负责人目录的映射表和安装说明。复用已部署的环境时，先加载当前容器的 CANN，再按映射表选择解释器。以下以深度估计的 `npu-m03-depth` 为例。

```bash
PROJECT_ASSETS=/data/lijianxu
CANN_ENV=/usr/local/Ascend/cann-8.5.0/set_env.sh
MODEL_ENV="$PROJECT_ASSETS/env/shared/npu-m03-depth"

npu-smi info
source "$CANN_ENV"
"$MODEL_ENV/bin/python" -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__); print(torch.ones(1, device="npu:0").item())'
```

使用其他模型时，将 `MODEL_ENV` 换成对应环境。若负责人环境说明要求先激活、初始化路径或挂载其基础环境，按该说明执行。已有环境的版本可用来核对选中的解释器。

| 已核对的环境 | Python | PyTorch | torch-npu |
| --- | --- | --- | --- |
| `npu-m07-classification` | 3.10.22 | 2.6.0+cpu | 2.6.0.post5 |
| `npu-m03-depth`、`npu-m05-feature4` | 3.11.16 | 2.7.1+cpu | 2.7.1.post2 |
| `npu-detection-cann850-py311-torch271` | 3.11.17 | 2.7.1+cpu | 2.7.1.post2 |
| `seg-pytorch-npu`、`mask-pytorch-npu` | 3.11.16 | 2.7.1+cpu | 2.7.1.post2 |

从基础镜像新装时，按模型映射选 Python 和安装清单，用说明中指定的方式创建隔离环境。安装清单需要离线 wheel 时，先按声明准备与 CPU 架构、Python、PyTorch 和 CANN 兼容的 wheel，再执行该环境页给出的安装命令。PyTorch 模型可用上面的张量检查确认 NPU 后端。ONNX 或 ACL 模型沿用该模型文档的运行时检查。

## 目录和评测入口

```text
910b/
├── README.md
├── dataset/               # 评测数据，按模型说明准备
└── <任务>/
    ├── README.md             # 若任务有独立首页
    ├── evaluate.py           # 若任务有公共评分器
    └── <负责人>/
        ├── environment/      # 环境映射和依赖声明
        └── models/ 或 Model/
            └── <模型>/
                ├── README.md
                └── inference.py
```

以模型 README 的评测协议为准。先准备权重、数据集和对应划分，再用所选 Python 运行模型入口。使用独立评分器的任务，把同一次推理的输出目录传给评分器。图像特征比较需要两份独立生成的产物，并让两端使用相同的样本和特征定义。有关样本规模、全量启动参数、指标和结果文件的位置，按模型说明执行。

按模型说明将评测数据放在 `910b/dataset/` 对应的子目录，或将运行参数指向实际的数据挂载路径。权重、逐样本清单和已安装的环境单独准备。使用本地评测清单的模型应按各自数据来源及运行说明准备对应输入。

部分评测脚本还需由使用者按模型说明提供本地评测清单、评分协议或运行配置。历史验收记录和样本指纹随评测资产管理。
