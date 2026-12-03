# 运行环境

SegFormer B0、SegFormer B1 和 MODNet 共用 `main` 环境进行推理、COCO 评测包导出和评测。模型与适配器的对应关系见环境映射表。 [model_environment.csv](model_environment.csv)

## 安装 CPU 环境

在项目根目录使用 Python 3.10 创建 `.venv`。先安装 PyTorch 的 CPU 构建，再安装项目依赖。根目录的 `requirements.txt` 引用同一份主环境清单。 [依赖清单](requirements-main.txt) · [PyTorch 安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

激活环境后，进入 `segmentation/` 并按项目说明运行三个阶段。 [运行命令](../../../README.md#在-cpu-上运行)
