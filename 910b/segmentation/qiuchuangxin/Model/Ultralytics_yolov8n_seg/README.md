# Ultralytics_yolov8n_seg

## 模型与评测方案

输入图像，输出各目标实例、类别和掩码。 本项目验证的任务为 **COCO 80类实例**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| COCO | `val2017` | 5,000 图像 |

使用 COCO 2017 官方验证集的全部 5,000 张图像。

本模型保留原生实例标注。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/Ultralytics_yolov8n_seg
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="Ultralytics_yolov8n_seg"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/Ultralytics_yolov8n_seg"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-yolo-npu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

复用已挂载的 `seg-yolo-npu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import torch, torch_npu; x = torch.ones(1, device="npu:0"); print(torch.__version__, torch_npu.__version__, x.item())'
```

### 数据与权重

从模型目录读取 `weights/model.json` 和 `weights/weights/` 内的权重及处理器配置。评测使用 COCO 的 val2017 划分。数据根默认是 `../../../../dataset/segmentation`。独立挂载时将 `SEG_DATA_ROOT` 设为含有 `COCO/` 数据子目录的绝对路径。

在对应的数据子目录准备 `dataset_manifest.json`、`evaluation_samples.jsonl` 及其引用的文件。

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset COCO --split val2017 \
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

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset COCO --split val2017 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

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
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.mIoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。 如需原生实例 AP，读取同一文件的 `native_instance_metrics`，登记时注明指标口径。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/Ultralytics_yolov8n_seg"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-yolo-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `COCO` 的 `val2017`，清单中共 5000 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`COCO/`

```text
COCO/
  dataset_manifest.json
  evaluation_samples.jsonl
  annotations_trainval2017/annotations/
  panoptic_annotations_trainval2017/annotations/
  panoptic_annotations_trainval2017/annotations/panoptic_val2017/panoptic_val2017/
  val2017/
```

COCO 2017 的验证集、实例标注和全景标注可从 [COCO 下载页](https://cocodataset.org/#download) 获取。以下命令下载官方压缩包并整理为项目的目录结构。下载和解压需要足够的本地磁盘空间。若目标目录已有可用数据，可直接运行后面的检查。

```bash
mkdir -p "$SEG_DATA_ROOT"
COCO_STAGE="$(mktemp -d "$SEG_DATA_ROOT/.coco.XXXXXX")"
curl --fail --location --retry 3 http://images.cocodataset.org/zips/val2017.zip -o "$COCO_STAGE/val2017.zip" &&
curl --fail --location --retry 3 http://images.cocodataset.org/annotations/annotations_trainval2017.zip -o "$COCO_STAGE/instances.zip" &&
curl --fail --location --retry 3 http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip -o "$COCO_STAGE/panoptic.zip" &&
mkdir "$COCO_STAGE/data" &&
unzip -q "$COCO_STAGE/val2017.zip" -d "$COCO_STAGE/data" &&
mkdir -p "$COCO_STAGE/data/annotations_trainval2017" "$COCO_STAGE/data/panoptic_annotations_trainval2017" &&
unzip -q "$COCO_STAGE/instances.zip" annotations/instances_val2017.json -d "$COCO_STAGE/data/annotations_trainval2017" &&
unzip -q "$COCO_STAGE/panoptic.zip" annotations/panoptic_val2017.json annotations/panoptic_val2017.zip -d "$COCO_STAGE/data/panoptic_annotations_trainval2017" &&
mkdir -p "$COCO_STAGE/data/panoptic_annotations_trainval2017/annotations/panoptic_val2017" &&
unzip -q "$COCO_STAGE/data/panoptic_annotations_trainval2017/annotations/panoptic_val2017.zip" -d "$COCO_STAGE/data/panoptic_annotations_trainval2017/annotations/panoptic_val2017" &&
COCO_STAGE="$COCO_STAGE" python3 - <<'PYCOCO'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['COCO_STAGE']) / 'data'
instance = 'annotations_trainval2017/annotations/instances_val2017.json'
panoptic = 'panoptic_annotations_trainval2017/annotations/panoptic_val2017.json'
for relative, expected in [(instance, 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'),
                           (panoptic, '454873a8a01114246066ac841750eb742df3b5e42ce927ef38b49690084ec75a')]:
    assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected, relative
instances = json.loads((root / instance).read_text())
pan = json.loads((root / panoptic).read_text())
images = {x['id']: x for x in instances['images']}
segments = {x['image_id']: x for x in pan['annotations']}
assert len(images) == len(segments) == 5000 and images.keys() == segments.keys()
rows = []
digest = hashlib.sha256()
for image_id in sorted(images):
    name = f'{image_id:012d}'
    assets = [
        {'path': f'val2017/{name}.jpg', 'role': 'image'},
        {'path': f'panoptic_annotations_trainval2017/annotations/panoptic_val2017/panoptic_val2017/{name}.png', 'role': 'ground_truth'},
        {'path': instance, 'role': 'instance_annotations'},
        {'path': panoptic, 'role': 'panoptic_annotations'},
    ]
    for asset in assets[:2]:
        checksum = hashlib.sha256((root / asset['path']).read_bytes()).hexdigest()
        digest.update(f"{asset['path']} {checksum}\n".encode())
    rows.append({'sample_id': f'val2017:{image_id}', 'source_sample_id': str(image_id),
                 'split': 'val2017', 'assets': assets, 'metadata': {'image_id': image_id}})
assert digest.hexdigest() == '73bf808c8a58a3e009f4f56bee37c03092181612858f14e31ef5b4c06a4e024e'
sample_bytes = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'COCO',
            'sample_count': len(rows), 'splits': [{'split': 'val2017', 'sample_count': len(rows)}],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('COCO val2017', len(rows), 'samples verified')
PYCOCO
```

校验成功且目标目录不存在时安装。

```bash
test ! -e "$SEG_DATA_ROOT/COCO" &&
  mv "$COCO_STAGE/data" "$SEG_DATA_ROOT/COCO" &&
  rm -rf "$COCO_STAGE"
```

已有数据可以运行以下检查，通过后跳过下载和整理。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['COCO']:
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

本模型使用 `seg-yolo-npu`，环境路径为 `$ENV_DIR`，共享范围为 `Ultralytics_yolov8n_seg`、`huyvux3005__manga109-segmentation-bubble`、`keremberke__yolov8m-pcb-defect-segmentation`、`keremberke__yolov8n-pothole-segmentation`、`kitsumed__yolov8m_seg-speech-bubble`。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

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
  -r "$PWD/segmentation/qiuchuangxin/Model/Ultralytics_yolov8n_seg/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/huyvux3005__manga109-segmentation-bubble/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/keremberke__yolov8m-pcb-defect-segmentation/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/keremberke__yolov8n-pothole-segmentation/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/kitsumed__yolov8m_seg-speech-bubble/requirements-npu.txt"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__, torch.ones(1, device="npu:0").item())'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

目标分支随 Git 交付 `weights/model.json` 和 `weights/runtime_dependencies.json`。从 Ultralytics 的 GitHub 发布页下载 `yolov8n-seg.pt`，放在 `weights/weights/yolov8n-seg.pt`，该路径由本模型的 `weights/model.json` 指定。下载完成后才将临时文件改名为目标文件。

```bash
WEIGHT="$MODEL_DIR/weights/weights/yolov8n-seg.pt"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.yolov8n-seg.pt.XXXXXX")"
  curl --fail --location --retry 3 \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt \
    --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

[Ultralytics 权重发布页](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

```text
weights/
  model.json  (877 bytes)
  runtime_dependencies.json  (396 bytes)
  weights/yolov8n-seg.pt
```

```bash
test -s "$MODEL_DIR/weights/model.json"
test -s "$MODEL_DIR/weights/runtime_dependencies.json"
find "$MODEL_DIR/weights" -type f -printf '%P %s bytes\n' | sort
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset COCO --split val2017 \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset COCO --split val2017 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
