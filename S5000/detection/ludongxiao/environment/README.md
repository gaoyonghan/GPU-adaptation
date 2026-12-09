# S5000 目标检测运行环境

目标检测模型沿用 `s5000-detection-unified:1.0`，镜像包含 Python 3.10.22、PyTorch 2.11.0.post2+musa5.2.0 和 MUSA 5.2。启动器根据每个模型的 `inference/s5000.json` 加载镜像中的依赖配置。

离线包及其校验文件位于原部署的 `detection/ldx/environment/`。这里记录对应的 [SHA-256 校验文件](s5000-detection-unified-1.0.tar.gz.sha256)。导入、推理和评测命令见[目标检测说明](../../README.md)。

[model_environment.csv](model_environment.csv) 汇总模型使用的数据集、镜像、依赖配置和运行覆盖。`requirements` 列引用本目录可查的依赖版本，镜像还内置部分原生流程使用的补充依赖。
