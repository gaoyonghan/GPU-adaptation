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

在云平台新建 910B 容器。在镜像选择页依次选择 **自定义镜像 → ccr-shenligong → 910b_cann8_5_0 → v0_1-20260911T071011Z，最后再将AFS挂载至/data路径**。这是当前项目的私有镜像，需要相应访问权限。挂载项目目录、数据和需要复用的环境，启动后先执行 `npu-smi info` 确认设备可见。

项目实例AFS的挂载目录为/data，使用 `/data/lijianxu` 作为共享工作根。若挂载位置不同，按实际位置填写模型文档的项目根、数据根和环境根变量。当前 GitHub 代码根为仓库中的 `910b/`。共享环境和评测资产可以独立挂载。


## 目录和评测入口

```text
910b/
├── README.md
├── dataset/               # 评测数据，按模型说明准备
├── env/               # 环境，按模型说明准备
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
## 复现入口

接下来的复现说明以**模型 README**，即models/ 或 Model/下的 README.md 的评测协议为准。**每个README下提供两种复现示例**暂未提供可以新建工作区并复用AFS资产的直接可用示例。读者可以根据自己的需求使用以下两种复现方案，**具体示例方案均在模型 README下提供**

### 1.基于本地AFS上现有的工作区

这部分示例基于项目实例AFS的挂载目录为/data，使用 `/data/lijianxu` 作为共享工作根，若挂载路径变化也需要改变对应的路径声明。可以进入/data/lijianxu下，基于其中已有的环境、数据集、模型权重等资产，直接运行对应的bash指令即可跑通运行。

### 2.无AFS的容器环境复现

本部分示例则面向无AFS现成工作区，需要从零搭建环境、准备数据集和权重的容器环境，先从下载本仓库开始：
```bash
git clone -b xu-group-910b-models --single-branch https://github.com/gaoyonghan/GPU-adaptation.git
```
进入'/910b'工作根
```bash
cd GPU-adaptation/910b
```
要求先根据README中的说明准备环境、权重、数据集和对应划分，再用所选 Python 运行模型入口。之后即可根据对应的bash指令跑通运行。

