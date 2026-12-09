# cmarkea--detr-layout-detection 昇腾 910B 适配

模型使用官方 DocLayNet core test（4,999 页），通过 `DetrForSegmentation` 输出检测框和语义掩码。

## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，环境使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。依赖版本见模型的 `requirements.txt`，环境映射见 `../../environment/model_environment.csv`。环境包含该模型所需的 py-cpuinfo 和 seaborn。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/cmarkea--detr-layout-detection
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

### 1. 下载 DocLayNet 官方测试集

从 [DocLayNet 官方地址](https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip)完整下载约 28 GiB 的 core 归档。保留 ZIP 原样，推理入口直接读取其中 4,999 页的 test 数据。

```bash
d="$PWD/dataset/doclaynet_test"; mkdir -p "$d"
curl -fL --retry 3 https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip -o "$d/DocLayNet_core.zip"
```

```text
910b/dataset/doclaynet_test/DocLayNet_core.zip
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
python -c 'import torch, torchvision, torch_npu, transformers; assert torch.npu.is_available(); print(torch.__version__, torchvision.__version__, torch_npu.__version__)'
~~~

### 3. 下载模型权重

最终布局为 `910b/detection/gaoyonghan/models/cmarkea--detr-layout-detection/weights/cmarkea/detr-layout-detection/{config.json,model.safetensors,preprocessor_config.json}`。公开来源为 https://huggingface.co/cmarkea/detr-layout-detection/tree/b30837562d210bde4a3a0bb246133f4fdeb29fbe。

```bash
weights="$PWD/detection/gaoyonghan/models/cmarkea--detr-layout-detection/weights/cmarkea/detr-layout-detection"
revision=b30837562d210bde4a3a0bb246133f4fdeb29fbe
mkdir -p "$weights"
declare -A sha256=(
  [config.json]=9e67f8609081c25a14027fa2f004052b1b5bf803e574804978a809534329bb5e
  [model.safetensors]=5c62c21bb71792988a0678ed6b450e4d8007d7bd1d17ed924dbe15b7566d51ab
  [preprocessor_config.json]=4185a6e43b4b1d765fe66d818df130d5f17fdb6c9679836cabea9b7ff473b0f7
)
for file in config.json model.safetensors preprocessor_config.json; do
  if ! printf '%s  %s\n' "${sha256[$file]}" "$weights/$file" | sha256sum --check --status; then
    curl -fL --retry 3 "https://huggingface.co/cmarkea/detr-layout-detection/resolve/$revision/$file" -o "$weights/$file.part"
    printf '%s  %s\n' "${sha256[$file]}" "$weights/$file.part" | sha256sum --check
    mv "$weights/$file.part" "$weights/$file"
  fi
done
(cd "$weights" && sha256sum --check <(printf '%s  %s\n' \
  9e67f8609081c25a14027fa2f004052b1b5bf803e574804978a809534329bb5e config.json \
  5c62c21bb71792988a0678ed6b450e4d8007d7bd1d17ed924dbe15b7566d51ab model.safetensors \
  4185a6e43b4b1d765fe66d818df130d5f17fdb6c9679836cabea9b7ff473b0f7 preprocessor_config.json))
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/cmarkea--detr-layout-detection"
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
