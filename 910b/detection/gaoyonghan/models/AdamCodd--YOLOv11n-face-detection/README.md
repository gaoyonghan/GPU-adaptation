# AdamCodd/YOLOv11n-face-detection 昇腾 910B 适配记录

## 环境

使用共享环境 npu-detection-cann850-py311-torch271，已在 Ascend 910B2C 的 npu:0 上验证：

- CANN 8.5.0
- Python 3.11.17
- PyTorch 2.7.1+cpu
- torch_npu 2.7.1.post2
- torchvision 0.22.1+cpu
- Ultralytics 8.4.0

模型权重为 weights/AdamCodd/YOLOv11n-face-detection/model.pt，SHA-256 为
f5b3aaa834fd0acde177a0e84577458baa079d1ae5e9f500a9d03ca7d3a54c81。

默认数据集父目录为模型目录相对路径 ../../../../dataset，使用其中的 widerface_val。也可以通过 MODEL_DATASET_ROOT 指定其他数据集父目录。

## 依赖

依赖已经随 `npu-dxx-detectionx` 和 `npu-detection-cann850-py311-torch271` 两个环境目录交付。迁移时可直接复用这两个目录中的已安装依赖。依赖版本仍以 `npu-detection-cann850-py311-torch271.txt` 为准。

已安装并验证的关键版本为 torch 2.7.1+cpu、torchvision 0.22.1+cpu、torch_npu 2.7.1.post2、Ultralytics 8.4.0、numpy 1.26.4、scipy 1.12.0、Pillow 11.1.0、opencv-python 4.11.0.86、pycocotools 2.0.8 和 Cython 3.0.12。原 requirements.txt 中的 CUDA、NVIDIA CUDA wheel 和 Triton 依赖已删除。

## 复用 AFS 资产

以下命令从模型目录执行。可用 `MODEL_ENV_ROOT` 和 `CANN_ROOT` 覆盖环境位置。数据集默认由模型目录下的 `paths.json` 解析，也可通过 `MODEL_DATASET_ROOT` 指定。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

~~~bash
cd /data/lijianxu/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
source "${CANN_ROOT:-/usr/local/Ascend/cann}/set_env.sh"

export YOLO_AUTOINSTALL=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# 在缺少可用的 WIDER FACE CPU 评分扩展时编译。
(
  cd /data/lijianxu/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection/inference/native/assets/widerface_evaluator
  python -c 'from bbox import bbox_overlaps' || python setup.py build_ext --inplace
)

python inference.py --phase full --output-root result/run_910b_002
python ../../evaluate.py --run-dir "$PWD/result/run_910b_002"
~~~

从模型目录复跑冒烟时，可在同一环境下使用以下两条命令。每次复跑应使用新的输出目录。

~~~bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_003
python ../../evaluate.py --run-dir "$PWD/result/run_smoke_003"
~~~

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行，路径 `/path/to/GPU-adaptation/910b` 代表用户实际检出的仓库路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 WIDER FACE 验证集

入口使用 WIDER FACE val，共 3,226 张图像。下载图像 ZIP 和四个 MAT 标注，已有完整目录可跳过下载。

```bash
d="$PWD/dataset/widerface_val"; mkdir -p "$d/data" "$d/eval_tools/ground_truth"
curl -fL --retry 3 https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/db171f1b7fedf4d3453e81297ff02f9915356d19/data/WIDER_val.zip -o "$d/data/WIDER_val.zip"
for f in wider_face_val wider_easy_val wider_medium_val wider_hard_val; do curl -fL --retry 3 "https://raw.githubusercontent.com/biubug6/Pytorch_Retinaface/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/widerface_evaluate/ground_truth/$f.mat" -o "$d/eval_tools/ground_truth/$f.mat"; done
```

```text
910b/dataset/widerface_val/{data/WIDER_val.zip,eval_tools/ground_truth/*.mat}
```
### 2. 创建或激活共享环境

六个目标模型共用 `npu-detection-cann850-py311-torch271`。环境建在 `910b/env/gaoyonghan/detection/`，映射为 Python 3.11.17、Ascend 910B、CANN 8.5.0、x86_64。以下命令在同一 Bash 会话执行。

~~~bash
shared_env=npu-detection-cann850-py311-torch271
env_dir="$PWD/env/gaoyonghan/detection/$shared_env"
requirements="$PWD/detection/gaoyonghan/environment/$shared_env.txt"
if [[ ! -x "$env_dir/bin/python" || ! -f "$env_dir/.requirements-installed" ]]; then
  python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
  python3.11 -m venv "$env_dir"
  "$env_dir/bin/python" -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu -r "$requirements"
  "$env_dir/bin/python" -m pip check
  touch "$env_dir/.requirements-installed"
else
  "$env_dir/bin/python" -m pip check
fi
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$env_dir/bin/activate"
python -m pip check
python -c 'import torch, torchvision, torch_npu, ultralytics, scipy; assert torch.npu.is_available(); print(torch.__version__, torchvision.__version__, torch_npu.__version__)'
~~~

### 3. 下载模型权重

最终布局为 `910b/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection/weights/AdamCodd/YOLOv11n-face-detection/model.pt`。公开来源为 https://huggingface.co/AdamCodd/YOLOv11n-face-detection/resolve/0e97fea5eacb1460b35725c929d813c7095841b5/model.pt。

```bash
weights="$PWD/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection/weights/AdamCodd/YOLOv11n-face-detection"
mkdir -p "$weights"
curl -fL --retry 3 "https://huggingface.co/AdamCodd/YOLOv11n-face-detection/resolve/0e97fea5eacb1460b35725c929d813c7095841b5/model.pt" -o "$weights/model.pt.part"
mv "$weights/model.pt.part" "$weights/model.pt"
printf "%s  %s\n" f5b3aaa834fd0acde177a0e84577458baa079d1ae5e9f500a9d03ca7d3a54c81 "$weights/model.pt" | sha256sum --check
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/AdamCodd--YOLOv11n-face-detection"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --max-images 10 --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

状态和评测摘要位于对应 `result/` 目录。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。

## 运行依赖

系统需提供 OpenCV 所需的 `libGL` 库。模型使用
