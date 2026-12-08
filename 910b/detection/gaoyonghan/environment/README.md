# gaoyonghan 检测环境

共享昇腾检测环境名称为 `npu-detection-cann850-py311-torch271`。

共享检测环境位于 `<env-root>/gaoyonghan/detection/npu-detection-cann850-py311-torch271`，基础 Python 位于 `<env-root>/shared/npu-dxx-detectionx`。

## 迁移环境

保留符号链接和可执行权限，复制以下两个环境目录。可用 `cp -a` 或保留链接的归档格式。模型代码、权重和数据按各模型说明部署。

- `npu-detection-cann850-py311-torch271` 包含模型包和 `overlays/` 下的专用依赖。
- `npu-dxx-detectionx` 提供 Python 3.11.17、标准库和运行库。

目标容器可以把两个目录放在任意位置。下面以保留原目录布局为例，可从任意工作目录执行。如果部署位置不同，把前两行改成新容器中的实际绝对路径。这两行会覆盖当前终端中此前保存的路径。每次复制或移动环境后，在目标容器执行一次路径初始化。后续执行各模型命令时，沿用当前终端的 `MODEL_ENV_ROOT`。

```bash
export MODEL_ENV_ROOT=/data/lijianxu/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271
export BASE_PYTHON_ENV=/data/lijianxu/env/shared/npu-dxx-detectionx

"$BASE_PYTHON_ENV/bin/python" -I -B -S "$MODEL_ENV_ROOT/bin/relocate-detection-env.py" &&
source "$MODEL_ENV_ROOT/bin/activate" &&
"$MODEL_ENV_ROOT/bin/python" -B -c 'import encodings, sys; print(sys.prefix, sys.base_prefix, encodings.__file__, sep="\n")'
```

如果提示 `No such file or directory`，检查 `"$BASE_PYTHON_ENV/bin/python"` 和 `"$MODEL_ENV_ROOT/bin/relocate-detection-env.py"` 是否都存在于新容器中。`sys.base_prefix` 和 `encodings` 的路径应落在 `BASE_PYTHON_ENV` 下。

目标容器需要兼容的 CPU 架构、系统库、昇腾驱动和 CANN。现有 NPU 运行配置使用 CANN 8.5.0。`jameslahm--yoloe` 的 A100 环境继续按模型文档部署。

## 本机激活

```bash
export MODEL_ENV_ROOT=/data/lijianxu/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271
source "$MODEL_ENV_ROOT/bin/activate"
export ASCEND_HOME=/usr/local/Ascend/cann-8.5.0
source "$ASCEND_HOME/set_env.sh"
```

依赖清单为 `npu-detection-cann850-py311-torch271.txt`。不同模型可以共用该环境，模型专用依赖需先核对版本兼容性。

YOLOS、Grounding DINO 和本批通过冒烟的 YOLOv10 模型共用此环境。模型映射及状态见 `model_environment.csv`。THU-MIG YOLOv10 由对应模型目录加载经哈希验证的 8.1.34 源码（提交 `453c6e38a51e9d1d5a2aa5fb7f1014a711913397`）。共享环境中的 Ultralytics 8.4.0 仍服务于其映射模型。

依赖清单已在现有环境执行离线 dry run，所需包均已安装。`pip check` 对 CANN 自带 `op-compile-tool` 报告了 `getopt`、`inspect`、`multiprocessing` 三项包元数据缺失，三项均已验证可从 Python 标准库导入。

### YOLOv5 和 YOLO11 旧版本环境

复用共享 NPU 虚拟环境。旧版 wheel 及新增依赖已缓存至 `<env-root>/gaoyonghan/detection/wheels/`。专用依赖安装在共享环境的 `overlays/` 子目录，公开入口根据 `inference/entrypoint.json` 自动选择。若在其他位置保存这些子目录，可设置 `MODEL_OVERLAY_ROOT`。

在已激活共享环境后，从含 `wheels/` 的环境父目录执行。以下命令用于重建独立层，模型依赖和层中的版本以对应清单为准。

```bash
python -m pip install --no-index --no-deps --find-links wheels --target "$VIRTUAL_ENV/overlays/npu-yolov5-common" \
  ipython==9.3.0 asttokens==3.0.0 executing==2.2.0 ipython_pygments_lexers==1.1.1 jedi==0.19.2 matplotlib-inline==0.1.7 parso==0.8.4 pexpect==4.9.0 prompt_toolkit==3.0.51 ptyprocess==0.7.0 pure_eval==0.2.3 Pygments==2.19.2 stack-data==0.6.3 traitlets==5.14.3 wcwidth==0.2.13 gitpython==3.1.45 gitdb==4.0.12 smmap==5.0.2 huggingface-hub==0.24.7
python -m pip install --no-index --no-deps --find-links wheels --target "$VIRTUAL_ENV/overlays/npu-yolov507006" yolov5==7.0.6
python -m pip install --no-index --no-deps --find-links wheels --target "$VIRTUAL_ENV/overlays/npu-yolov507014" yolov5==7.0.14
python -m pip install --no-index --no-deps --find-links wheels --target "$VIRTUAL_ENV/overlays/npu-ultralytics83123" ultralytics==8.3.123
```

两版 YOLOv5 共享 Hub 0.24.7 与 IPython 层，沿用基础环境提供的通用计算库。YOLOv5 的预训练数据下载和训练集成入口所声明的 Roboflow、SAHI 未加入本地推理依赖。THOP 导入由基础环境的 ultralytics-thop 提供。运行清单分别为 `npu-detection-yolov507006.txt`、`npu-detection-yolov507014.txt`、`npu-detection-ultralytics83123.txt`。Nemotron 模型复用基础环境。Page Elements 的 DocLayNet 和 InfoDet 均已完成十图验证。


### YOLO11、YOLO26、YOLOv8 和服饰检测

当前批次复用 `npu-detection-cann850-py311-torch271`。COCO 原生验证使用 faster-coco-eval 1.6.7，ONNX 探针和 Xenova 使用 onnxruntime-cann 1.23.2。Fashionpedia 和作者服饰测试分片使用 PyArrow 19.0.1。

`yainage90--fashion-object-detection` 的入口会从共享环境的 `overlays/npu-fashion-detection-py311` 加载专用依赖。该层隔离 TorchMetrics 1.4.1 和 Pydantic 2.10.6。从共享环境与 `wheels/` 的父目录重建该层。

```bash
source npu-detection-cann850-py311-torch271/bin/activate
python -m pip install --no-index --no-deps --find-links wheels \
  --target "$VIRTUAL_ENV/overlays/npu-fashion-detection-py311" \
  torchmetrics==1.4.1 pydantic==2.10.6 pydantic-core==2.27.2 annotated-types==0.7.0 \
  albumentations==1.4.24 albucore==0.0.23 simsimd==6.5.16 stringzilla==5.3.2
```

模型入口环境与验证状态见 [model_environment.csv](model_environment.csv)。

补齐数据后重新验证的人脸模型使用共享环境新增的 OmegaConf 2.3.0 和 antlr4-python3-runtime 4.9.3，wheel 已缓存。需要恢复这两个依赖时，激活共享环境，从含 `wheels/` 的环境父目录执行。

```bash
python -m pip install --no-index --find-links wheels omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
```
