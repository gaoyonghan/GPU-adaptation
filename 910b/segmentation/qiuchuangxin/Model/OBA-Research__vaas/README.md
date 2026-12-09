# OBA-Research__vaas

## 模型与评测方案

输入图像，预测篡改区域。统一评测读取像素掩码，计算区域重叠和区域 AP。 本项目验证的任务为 **图像篡改/异常定位**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| CASIA2 | `full_public_evaluation_corpus` | 12,614 图像 |
| DF2023 | `seed42_train_holdout_10000` | 10,000 图像 |

评测现有清单覆盖的全部公开语料。真实图使用空掩码，篡改图使用配对标注。清单记录了 17 对图像与标注尺寸不一致的样本，现有评分流程按最近邻对齐。

沿用固定种子 42 从 DF2023 V15 训练语料分两步抽取的 10,000 张验证样本。测试范围以冻结清单为准。

各数据集各自运行与评分，登记时注明数据集和划分。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/OBA-Research__vaas
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="OBA-Research__vaas"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/OBA-Research__vaas"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-pytorch-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

复用已挂载的 `seg-pytorch-npu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import torch, torch_npu; x = torch.ones(1, device="npu:0"); print(torch.__version__, torch_npu.__version__, x.item())'
```

### 数据与权重

从模型目录读取 `weights/model.json` 和 `weights/weights/` 内的权重及处理器配置。评测使用 CASIA2 的 full_public_evaluation_corpus 划分。数据根默认是 `../../../../dataset/segmentation`。独立挂载时将 `SEG_DATA_ROOT` 设为含有 `CASIA2/` 数据子目录的绝对路径。

在对应的数据子目录准备 `dataset_manifest.json`、`evaluation_samples.jsonl` 及其引用的文件。

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CASIA2 --split full_public_evaluation_corpus \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备，以及 `timing.json` 中的 `mean_forward_ms` 和样本数。迁移细节见 [npu_fit.md](npu_fit.md)。

### 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

### CASIA2 · full_public_evaluation_corpus

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CASIA2 --split full_public_evaluation_corpus \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

### DF2023 · seed42_train_holdout_10000

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DF2023 --split seed42_train_holdout_10000 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

各数据集分别运行和评分。下面的评分命令使用当前会话中最后一次设置的 `RUN_DIR`。

全量结果中的指标见 `$RUN_DIR/results.json`，计时见 `$RUN_DIR/timing.json`，评测包位于 `$RUN_DIR/coco_bundle/`。

如需对已有评测包单独评分，在同一会话运行下面的命令。重新打开终端时，请先填写路径、激活环境，再将 `RUN_DIR` 指向对应的全量运行目录。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

### 5. 验收结果

| 文件 | 核对内容 |
| --- | --- |
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.IoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。 当前统一评分针对像素区域。图像级分数及其 ROC 指标应使用各自协议。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/OBA-Research__vaas"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `CASIA2` 的 `full_public_evaluation_corpus`，清单中共 12614 条样本；`DF2023` 的 `seed42_train_holdout_10000`，清单中共 10000 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`CASIA2/`

```text
CASIA2/
  dataset_manifest.json
  evaluation_samples.jsonl
  Au/
  CASIA 2 Groundtruth/
  Tp/
```
`DF2023/`

```text
DF2023/
  dataset_manifest.json
  evaluation_samples.jsonl
  DF2023_V15_train/COCO_V15/
  DF2023_V15_train/COCO_V15_GT/
```

请手动下载 CASIA 2.0 图像及篡改区域标注。图像和标注获取方式见 [CASIA 2.0 标注发布页](https://github.com/namtpham/casia2groundtruth)，整理到 `910b/dataset/segmentation/CASIA2/` 下的 `Au/`、`Tp/` 和 `CASIA 2 Groundtruth/`。发布页提供修订版及原版获取说明，下面的校验会检查文件是否与本项目使用的版本一致。

请从 [DF2023 数据集发布页](https://zenodo.org/records/7326540) 手动下载 DF2023 V15 训练图像及掩码，分别放入 `910b/dataset/segmentation/DF2023/DF2023_V15_train/COCO_V15/` 和 `COCO_V15_GT/`。本项目从训练集中按 seed 42 选取 10,000 条 holdout 样本。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYCASIA'
import hashlib
import json
import os
import re
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'CASIA2'
split = 'full_public_evaluation_corpus'
rows = []
for image in sorted(p for p in (root / 'Au').iterdir() if p.is_file() and not p.name.startswith('.')):
    name = 'au:' + image.stem
    rows.append({'sample_id': f'{split}:{name}', 'source_sample_id': name, 'split': split,
                 'assets': [{'path': image.relative_to(root).as_posix(), 'role': 'image'}],
                 'metadata': {'label': 0}})
images = {p.stem.rsplit('_', 1)[-1]: p for p in (root / 'Tp').iterdir() if p.is_file() and not p.name.startswith('.')}
masks = {}
for path in (root / 'CASIA 2 Groundtruth').glob('*.png'):
    match = re.search(r'_(\d+)_gt\d*$', path.stem)
    if match:
        name = match.group(1)
        assert name not in masks, name
        masks[name] = path
assert len(rows) == 7491 and len(images) == len(masks) == 5123 and images.keys() == masks.keys()
for name in sorted(images):
    rows.append({'sample_id': f'{split}:{name}', 'source_sample_id': name, 'split': split,
                 'assets': [{'path': images[name].relative_to(root).as_posix(), 'role': 'image'},
                            {'path': masks[name].relative_to(root).as_posix(), 'role': 'mask'}],
                 'metadata': {'label': 1}})
digest = hashlib.sha256()
for row in rows:
    for asset in row['assets']:
        path = asset['path']
        checksum = hashlib.sha256((root / path).read_bytes()).hexdigest()
        digest.update(f"{path} {checksum}\n".encode())
assert digest.hexdigest() == 'f21c528be7e754944a91317bafddafc9daa0be36aa52d28ddc3eabe53e04edae'
samples = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(samples)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'CASIA2', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': len(rows)}],
            'sample_manifest_sha256': hashlib.sha256(samples).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('CASIA2', len(rows), 'samples verified')
PYCASIA
```

DF2023 的完整训练图像和标注整理到上述目录后，先完成第 2 节环境准备，再回到这里按原筛选规则生成索引。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python - <<'PYDF'
import hashlib
import json
import os
import random
from pathlib import Path
import torch
root = Path(os.environ['SEG_DATA_ROOT']) / 'DF2023'
images = sorted((root / 'DF2023_V15_train/COCO_V15').glob('*.jpg'), key=lambda p: p.name.lower())
assert len(images) == 1000000, len(images)
random.Random(42).shuffle(images)
subset = images[:100000]
permutation = torch.randperm(100000, generator=torch.Generator().manual_seed(42)).tolist()
selected = [subset[index] for index in permutation[-10000:]]
ordered = ''.join(image.stem + '\n' for image in selected).encode()
assert hashlib.sha256(ordered).hexdigest() == '3455d20035d84d2588ffa4ae56b3877dc344996200c246097d9b6277936f386b', '选择顺序与项目历史划分不一致'
rows = []
digest = hashlib.sha256()
for rank, image in enumerate(selected):
    name = image.stem
    assets = [{'path': image.relative_to(root).as_posix(), 'role': 'image'},
              {'path': f'DF2023_V15_train/COCO_V15_GT/{name}_GT.png', 'role': 'mask'}]
    for asset in assets:
        path = asset['path']
        checksum = hashlib.sha256((root / path).read_bytes()).hexdigest()
        digest.update(f"{path} {checksum}\n".encode())
    rows.append({'sample_id': f'seed42_train_holdout_10000:{name}', 'source_sample_id': name,
                 'split': 'seed42_train_holdout_10000', 'assets': assets,
                 'metadata': {'label': 1, 'selection_rank': rank}})
assert digest.hexdigest() == '0f73df9f8f7d94998b93c4f29293c864dc961c1e5ad8ba419b1f3f09c8000b09'
samples = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(samples)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'DF2023', 'sample_count': len(rows),
            'splits': [{'split': 'seed42_train_holdout_10000', 'sample_count': len(rows)}],
            'sample_manifest_sha256': hashlib.sha256(samples).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('DF2023', len(rows), 'samples verified')
PYDF
```

已有数据可运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['CASIA2', 'DF2023']:
    directory = root / name
    manifest = json.loads((directory / 'dataset_manifest.json').read_text())
    sample_file = directory / 'evaluation_samples.jsonl'
    sample_bytes = sample_file.read_bytes()
    expected = manifest.get('sample_manifest_sha256')
    if expected:
        assert hashlib.sha256(sample_bytes).hexdigest() == expected, name
    rows = [json.loads(line) for line in sample_bytes.decode().splitlines() if line.strip()]
    assert len(rows) == manifest['sample_count'], name
    missing = [asset['path'] for row in rows for asset in row['assets'] if not (directory / asset['path']).is_file()]
    assert not missing, (name, missing[:10])
    archives = {}
    for row in rows:
        for asset in row['assets']:
            if asset.get('archive_member'):
                archive_path = directory / asset['path']
                if archive_path not in archives:
                    with tarfile.open(archive_path) as archive:
                        archives[archive_path] = set(archive.getnames())
                assert asset['archive_member'] in archives[archive_path], asset
    print(name, len(rows), 'samples, referenced files present')
PYDATA
```

### 2. 创建或激活共享环境

本模型使用 `seg-pytorch-npu`，环境路径为 `$ENV_DIR`，该环境由 53 个模型共享，见 [环境映射](../../environment/model_environment.csv)。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

若 `$ENV_DIR/bin/activate` 存在，先激活并检查。检查通过后直接复用。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
source "$ENV_DIR/bin/activate"
python --version
python -m pip check
MODEL_DIR="$MODEL_DIR" python - <<'PYVERS'
import os
import sys
from importlib.metadata import version
from pathlib import Path
assert sys.version_info[:2] == (3, 11)
for line in (Path(os.environ["MODEL_DIR"]) / "requirements-npu.txt").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "==" in line:
        name, expected = line.split("==", 1)
        actual = version(name)
        assert actual == expected, (name, actual, expected)
        print(name, actual)
PYVERS
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

首次创建时从 `910b/` 根目录执行以下命令，安装完成后执行上面的版本与设备检查。现有环境检查失败时，在移走旧环境后重建。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
python3.11 -m venv --copies "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'torch-npu==2.7.1.post2' \
  -r "$PWD/segmentation/qiuchuangxin/Model/CIDAS__clipseg-rd64-refined/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/ChongCong__Medical-SAM3/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/bwittmann__vesselFM/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/PramaLLC__BEN2/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/shi-labs__oneformer_ade20k_swin_tiny/requirements-npu.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

模型文件来自 [OBA-Research/vaas](https://huggingface.co/OBA-Research/vaas)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/px_model.pth`
- `weights/ref_stats.pth`

```bash
WEIGHT="$MODEL_DIR/weights/weights/px_model.pth"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.px_model.pth.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/OBA-Research/vaas/resolve/main/px_model.pth' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
WEIGHT="$MODEL_DIR/weights/weights/ref_stats.pth"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.ref_stats.pth.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/OBA-Research/vaas/resolve/main/ref_stats.pth' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

模型还需要两个骨干模型权重。

```bash
WEIGHT="$MODEL_DIR/weights/weights/backbones/google-vit-base-patch16-224/model.safetensors"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/backbones/google-vit-base-patch16-224"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/backbones/google-vit-base-patch16-224/.model.safetensors.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/google/vit-base-patch16-224/resolve/main/model.safetensors' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
WEIGHT="$MODEL_DIR/weights/weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512/pytorch_model.bin"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512/.pytorch_model.bin.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512/resolve/main/pytorch_model.bin' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

```text
weights/
  model.json  (808 bytes)
  runtime_dependencies.json  (425 bytes)
  weights/backbones/google-vit-base-patch16-224/config.json  (69665 bytes)
  weights/backbones/google-vit-base-patch16-224/model.safetensors  (346293852 bytes)
  weights/backbones/google-vit-base-patch16-224/preprocessor_config.json  (160 bytes)
  weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512/config.json  (6885 bytes)
  weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512/preprocessor_config.json  (271 bytes)
  weights/backbones/nvidia-segformer-b1-finetuned-ade-512-512/pytorch_model.bin  (54944801 bytes)
  weights/px_model.pth  (54798133 bytes)
  weights/ref_stats.pth  (1845 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CASIA2 --split full_public_evaluation_corpus \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CASIA2 --split full_public_evaluation_corpus \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DF2023 --split seed42_train_holdout_10000 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
