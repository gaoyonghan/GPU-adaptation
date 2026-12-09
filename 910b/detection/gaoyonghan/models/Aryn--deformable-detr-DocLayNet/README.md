# Aryn--deformable-detr-DocLayNet 昇腾 910B 适配

模型使用 DocLayNet competition split（498 页），并生成推理入口所需的标注、图像归档和类别映射文件。

## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`，环境使用 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。依赖版本见模型的 `requirements.txt`，环境映射见 `../../environment/model_environment.csv`。环境包含该模型所需的 py-cpuinfo 和 seaborn。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从模型目录运行。数据集父目录默认解析为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 覆盖。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/Aryn--deformable-detr-DocLayNet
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

### 1. 下载 DocLayNet 竞赛集

入口使用公开竞赛集的 498 页、9,158 个标注和 11 类。下载两个归档，从官方 COCO JSON 生成入口要求的标注和图像索引。官方归档没有四域标签，统一评测使用 498 页合并 COCO bbox 指标。

```bash
d="$PWD/dataset/supplemental_20260905/model19"; mkdir -p "$d"
base=https://ds4sd-icdar23-doclaynet-competition.s3.eu-de.cloud-object-storage.appdomain.cloud
curl -fL --retry 3 "$base/competition-dataset-public.zip" -o "$d/competition-dataset-public.zip"
curl -fL --retry 3 "$base/competition_dataset_groundtruth.zip" -o "$d/competition_dataset_groundtruth.zip"
python3.11 - "$d" "$base" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

root, base = Path(sys.argv[1]), sys.argv[2]
with ZipFile(root / "competition-dataset-public.zip") as public, ZipFile(root / "competition_dataset_groundtruth.zip") as truth:
    annotation = json.loads(truth.read("coco.json"))
    published = json.loads(public.read("coco.json"))
    assert annotation["images"] == published["images"]
    assert annotation["categories"] == published["categories"]
    assert len(annotation["images"]) == 498 and len(annotation["annotations"]) == 9158
    assert len(annotation["categories"]) == 11
    members = {page["file_name"]: "PNG/" + page["file_name"] for page in annotation["images"]}
    assert set(members.values()) <= set(public.namelist())

annotation["info"] = {"source": base + "/competition_dataset_groundtruth.zip", "note": "Only COCO info/licenses defaults added; original images/annotations/categories unchanged."}
annotation["licenses"] = []
payload = (json.dumps(annotation, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
assert hashlib.sha256(payload).hexdigest() == "19d9ac607176e3a36bcffd658e096576c37bc03090f4341211419ef247cc9787"
(root / "annotation.json").write_bytes(payload)
(root / "domain_mapping.json").write_text(json.dumps({str(page["id"]): None for page in annotation["images"]}, indent=2) + "\n")
prepared = {"image_archive": "competition-dataset-public.zip", "image_members": members, "annotation_sha256": hashlib.sha256(payload).hexdigest()}
(root / "prepared.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n")
PY
```

最终目录保留两个 ZIP、`annotation.json`、`domain_mapping.json` 和 `prepared.json`。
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

最终布局为 `910b/detection/gaoyonghan/models/Aryn--deformable-detr-DocLayNet/weights/Aryn/deformable-detr-DocLayNet/{config.json,model.safetensors,preprocessor_config.json}`。公开来源为 https://huggingface.co/Aryn/deformable-detr-DocLayNet/tree/d5503a90ae08dd43565de6984a5dd7924cad2400。

```bash
set -e
weights="$PWD/detection/gaoyonghan/models/Aryn--deformable-detr-DocLayNet/weights/Aryn/deformable-detr-DocLayNet"
mkdir -p "$weights"
while read -r sha file; do
  if ! printf '%s  %s\n' "$sha" "$weights/$file" | sha256sum --check --status; then
    curl -fL --retry 3 "https://huggingface.co/Aryn/deformable-detr-DocLayNet/resolve/d5503a90ae08dd43565de6984a5dd7924cad2400/$file" -o "$weights/$file.part"
    printf '%s  %s\n' "$sha" "$weights/$file.part" | sha256sum --check
    mv "$weights/$file.part" "$weights/$file"
  fi
done <<'SHA256'
01d2bd3356abd64b84b837294782b28a4052f1a36b19e3a9c7d84f75ee15d5e6 config.json
e3861d34685d3b36e5f38370597daf98fb2f98a852cfa5c125035057ded06809 model.safetensors
6eb5442e705395d5b9699782b18668733f81ba9f8f81729be33ca3526fd43641 preprocessor_config.json
SHA256
```

### 4. 运行推理和评测

在同一已激活 Bash 会话中，先运行冒烟、评测，再运行全量、评测。

```bash
cd "$PWD/detection/gaoyonghan/models/Aryn--deformable-detr-DocLayNet"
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
