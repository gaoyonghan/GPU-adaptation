# atalaydenknalbant--Yolov13 昇腾 910B 适配

YOLOv13 使用 COCO 2017 val（5,000 张图像）、冻结的 `yolov13n.pt` 权重和模型目录附带的 YOLOv13 fork。

## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，环境使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。依赖版本见模型的 `requirements.txt`，环境映射见 `../../environment/model_environment.csv`。环境包含该模型所需的 py-cpuinfo 和 seaborn。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/atalaydenknalbant--Yolov13
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```

已存在的结果目录会被拒绝覆盖。复跑更换两条命令中的目录名。

全量推理和评测使用独立结果目录 `run_910b_001`。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行，路径 `/path/to/GPU-adaptation/910b` 代表用户实际检出的仓库路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 COCO 2017 验证集

入口使用 COCO 2017 val2017 的 5,000 张图像。该目录可与其他 COCO 模型共用。

```bash
d="$PWD/dataset/COCO2017"; mkdir -p "$d"
for item in "val2017.zip|https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip" "annotations_trainval2017.zip|https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"; do
  file=${item%%|*}; url=${item#*|}
  if [[ ! -s "$d/$file" ]] || ! unzip -tq "$d/$file" >/dev/null; then
    curl -fL --retry 3 "$url" -o "$d/$file.part"
    unzip -tq "$d/$file.part"
    mv "$d/$file.part" "$d/$file"
  fi
done
unzip -Z1 "$d/val2017.zip" | grep -q '^val2017/000000000139.jpg$'
unzip -Z1 "$d/annotations_trainval2017.zip" | grep -q '^annotations/instances_val2017.json$'
```

```text
910b/dataset/COCO2017/{val2017.zip,annotations_trainval2017.zip}
```
YOLOv13 入口校验 `iMoonLab/yolov13@70f23ede45ee00a30cf6139c3d1ea7abe3df4eec`，源码快照随仓库交付。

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
python -c 'import torch, torchvision, torch_npu, ultralytics; assert torch.npu.is_available(); print(torch.__version__, torchvision.__version__, torch_npu.__version__)'
~~~

### 3. 下载模型权重

最终布局为 `910b/detection/gaoyonghan/models/atalaydenknalbant--Yolov13/weights/atalaydenknalbant/Yolov13/yolov13n.pt`。公开来源为 https://huggingface.co/atalaydenknalbant/Yolov13/resolve/993779298f08c7bbb896eb82abd45fc3d8f94f61/yolov13n.pt。

```bash
weights="$PWD/detection/gaoyonghan/models/atalaydenknalbant--Yolov13/weights/atalaydenknalbant/Yolov13"
mkdir -p "$weights"
curl -fL --retry 3 "https://huggingface.co/atalaydenknalbant/Yolov13/resolve/993779298f08c7bbb896eb82abd45fc3d8f94f61/yolov13n.pt" -o "$weights/yolov13n.pt.part"
mv "$weights/yolov13n.pt.part" "$weights/yolov13n.pt"
printf "%s  %s\n" 6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7 "$weights/yolov13n.pt" | sha256sum --check
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/atalaydenknalbant--Yolov13"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke  --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

状态和评测摘要位于对应 `result/` 目录。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
