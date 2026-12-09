# WildDet3D 昇腾 910B 适配

WildDet3D 在 Ascend 910B 上使用官方 InTheWild v3 val、text prompt 配置和单目 LingBot-Depth。推理使用 `weights/allenai/WildDet3D/wilddet3d_alldata_all_prompt_v1.0.pt`。

## 复用 AFS 资产

共享环境条件为 x86_64、Ascend 910B、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。复用共享环境，在其上安装了 Vis4D 1.0.0、Lightning 2.6.5、SAM3 和 LingBot-Depth 的 Python 依赖及 Ninja。首次运行通过主机 C++ 编译器和 Ninja 构建 CPU 3D IoU，扩展缓存默认在环境的 `share/torch_extensions/`。[Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

以下命令从模型目录执行。可通过 `ASCEND_HOME` 和 `MODEL_ENV_ROOT` 指定其他安装位置。默认数据集父目录从模型目录解析，可用 `MODEL_DATASET_ROOT` 指定。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/allenai--WildDet3D
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```

`inference.py` 要求每次推理使用新的结果目录。复跑时可将两条冒烟命令中的 `run_smoke` 同时改为 `run_smoke_002`。评测器的相对 `--run-dir` 路径从 `detection/` 解析。

全量推理和评测使用以下独立结果目录。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

运行输出、状态文件和评测摘要保存在指定的 `result/<运行目录>/` 下。

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行，路径 `/path/to/GPU-adaptation/910b` 代表用户实际检出的仓库路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 WildDet3D-Bench 验证集数据

入口使用固定提交 `c4cda2ca7cad9be89c86df94a90e0313157ddc4b` 的 InTheWild v3 val 标注，包括 COCO train 1,113 张、COCO val 424 张和 Objects365 val 933 张图像。下载 [WildDet3D-Bench 标注](https://huggingface.co/datasets/allenai/WildDet3D-Bench)，COCO 图像从 [COCO 官方下载页](https://cocodataset.org/#download)获取。Objects365 val 图像需先在 [Objects365 官方网站](https://www.objects365.org/download.html)注册，再下载验证集归档。

Objects365 归档解压后放在 `910b/dataset/wilddet3d_val/source_archives/objects365_val/`，保留归档内的目录层级及 `obj365_val_*.jpg` 文件名。按标注中的 `file_path` 整理后，数据目录应包含以下文件。COCO 图像使用 COCO 归档中的原始 JPG 文件名。

WildDet3D-Bench 标注和 COCO train/val 图像归档可公开下载。解压 COCO ZIP 后，将图像按 `images/coco_train/` 和 `images/coco_val/` 目录整理。Objects365 文件需完成官方注册后人工下载，再按入口标注中的文件名整理。

```bash
d="$PWD/dataset/wilddet3d_val"; coco="$PWD/dataset/COCO2017"
mkdir -p "$d/annotations" "$d/source_archives/objects365_val" "$coco"
curl -fL --retry 3 https://huggingface.co/datasets/allenai/WildDet3D-Bench/resolve/c4cda2ca7cad9be89c86df94a90e0313157ddc4b/annotations/InTheWild_v3_val.json -o "$d/annotations/InTheWild_v3_val.json"
for split in train2017 val2017; do
  curl -fL --retry 3 "https://images.cocodataset.org/zips/$split.zip" -o "$coco/$split.zip"
done
```

```text
910b/dataset/wilddet3d_val/
├── annotations/InTheWild_v3_val.json
├── images/
│   ├── coco_train/   # 1,113 张 COCO train 图像
│   ├── coco_val/     # 424 张 COCO val 图像
│   └── obj365_val/   # 933 张 Objects365 val 图像，文件名对应标注 file_path
└── source_archives/objects365_val/   # 解压后的 Objects365 val 原始图像及目录层级
```

首次使用还需准备入口校验的官方源码。固定提交为 WildDet3D `1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a`、SAM3 `159490bb13108749dd5ceff68f42cd1792e60641`、LingBot-Depth `ff29de5bf433d1b1519cd851da00bc652668964a`、utils3d `ca3e9ac015ab3473a37ea60f2f55063696638416`、vis4d_cuda_ops `d2478d80045b62f85be19235981a63ea9bc8db66`。

```bash
python detection/gaoyonghan/models/allenai--WildDet3D/inference/native/download_official_source.py --source-root "$PWD/detection/gaoyonghan/models/allenai--WildDet3D/resources/runtime/assets/workspace/official_sources/object_detection"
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
python -c 'import torch, torchvision, torch_npu, vis4d, lightning; assert torch.npu.is_available(); print(torch.__version__, torchvision.__version__, torch_npu.__version__)'
~~~

### 3. 下载模型权重

最终布局为 `910b/detection/gaoyonghan/models/allenai--WildDet3D/weights/allenai/WildDet3D/wilddet3d_alldata_all_prompt_v1.0.pt`。公开来源为 https://huggingface.co/allenai/WildDet3D/resolve/161edb26239f58d8973045517d9c8b179c515f73/wilddet3d_alldata_all_prompt_v1.0.pt。

```bash
weights="$PWD/detection/gaoyonghan/models/allenai--WildDet3D/weights/allenai/WildDet3D"
mkdir -p "$weights"
curl -fL --retry 3 "https://huggingface.co/allenai/WildDet3D/resolve/161edb26239f58d8973045517d9c8b179c515f73/wilddet3d_alldata_all_prompt_v1.0.pt" -o "$weights/wilddet3d_alldata_all_prompt_v1.0.pt.part"
mv "$weights/wilddet3d_alldata_all_prompt_v1.0.pt.part" "$weights/wilddet3d_alldata_all_prompt_v1.0.pt"
printf "%s  %s\n" f8b6a9e548f733ba62625a0d2adc4b0f4fdb6007ee11d9927f9c1027010fee57 "$weights/wilddet3d_alldata_all_prompt_v1.0.pt" | sha256sum --check
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/allenai--WildDet3D"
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
