# Anzhc--Anzhcs_YOLOs 昇腾 910B 适配

模型使用 LaPa 官方 test（2,000 张图像），将标签 1–9 合并为人脸掩码并生成外接框。权重为 `Anzhc Face seg 640 v4 y11n.pt`。

## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，环境使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。依赖版本见模型的 `requirements.txt`，环境映射见 `../../environment/model_environment.csv`。环境包含该模型所需的 py-cpuinfo 和 seaborn。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/Anzhc--Anzhcs_YOLOs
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

### 1. 下载 LaPa 官方测试集

LaPa test 包含 2,000 张 JPG 图像及对应的 PNG 标签。先接受 [LaPa 非商业使用条款](https://github.com/jd-opensource/lapa-dataset)，再从作者提供的 [Google Drive 或百度网盘](https://github.com/jd-opensource/lapa-dataset#download)人工下载。百度网盘提取码为 `LaPa`。

将归档放在 `910b/dataset/lapa_candidate/LaPa.tar.gz`。解压后的目录和文件格式如下，图像与标签文件名一一对应。

```text
910b/dataset/lapa_candidate/LaPa.tar.gz
910b/dataset/lapa_candidate/LaPa/test/
├── images/   # 2,000 个 JPG 文件
└── labels/   # 2,000 个 PNG 文件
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
python -c 'import torch, torchvision, torch_npu, ultralytics; assert torch.npu.is_available(); print(torch.__version__, torchvision.__version__, torch_npu.__version__)'
~~~

### 3. 下载模型权重

最终布局为 `910b/detection/gaoyonghan/models/Anzhc--Anzhcs_YOLOs/weights/Anzhc/Anzhcs_YOLOs/Anzhc Face seg 640 v4 y11n.pt`。公开来源为 https://huggingface.co/Anzhc/Anzhcs_YOLOs/resolve/f5a2306d7fed4f3cfc26c25ff1ab2e3f3cfce855/Anzhc%20Face%20seg%20640%20v4%20y11n.pt。

```bash
weights="$PWD/detection/gaoyonghan/models/Anzhc--Anzhcs_YOLOs/weights/Anzhc/Anzhcs_YOLOs"
mkdir -p "$weights"
curl -fL --retry 3 "https://huggingface.co/Anzhc/Anzhcs_YOLOs/resolve/f5a2306d7fed4f3cfc26c25ff1ab2e3f3cfce855/Anzhc%20Face%20seg%20640%20v4%20y11n.pt" -o "$weights/Anzhc Face seg 640 v4 y11n.pt.part"
mv "$weights/Anzhc Face seg 640 v4 y11n.pt.part" "$weights/Anzhc Face seg 640 v4 y11n.pt"
printf "%s  %s\n" 1e77ad7bd349babd8a4a90478bfc965348642b63a8d95d3b43ee13db42fd0a64 "$weights/Anzhc Face seg 640 v4 y11n.pt" | sha256sum --check
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/Anzhc--Anzhcs_YOLOs"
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
