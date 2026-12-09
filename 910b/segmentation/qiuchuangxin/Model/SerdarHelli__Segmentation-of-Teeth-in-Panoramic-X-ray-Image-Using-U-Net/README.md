# SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net

## 模型与评测方案

输入全景牙科 X 光片，输出牙齿区域的二值掩码。 本项目验证的任务为 **2D牙齿二值分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| Teeth | `author_fixed_holdout` | 11 图像 |

沿用发布 checkpoint 的固定划分，选择原图编号 106 到 116，用其灰度标注评估二值掩码。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net"
SEG_DATA_ROOT="${SEG_DATA_ROOT:-$DATA_ROOT/segmentation}"
ENV_DIR="$ENV_ROOT/qiuchuangxin/seg-keras-cpu"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
```

### 2. 加载并激活环境

复用已挂载的 `seg-keras-cpu`，推理和评分使用同一个环境。整体迁移时保留 `env/` 内的共享基础环境与相对布局，详见环境说明。

TensorFlow 在 CPU 上预处理，CANN ACL 使用已编译的 OM 在 910B 上执行模型。

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate"
```

激活后执行对应的运行时自检，再进行单样本检查。

```bash
python -c 'import tensorflow, tf_keras, acl; print("TensorFlow", tensorflow.__version__, "ACL import OK")'
```

### 数据与权重

本地权重为 `weights/weights`。数据使用 Teeth 的 test 划分。数据目录应包括评测清单及其引用的图像和原始灰度标注。

### Ascend 模型资产

推理使用 `weights/weights/teeth.om`。该文件由原始 TensorFlow SavedModel以 FP32、固定输入 `1×512×512×1` 编译。已有 OM 时直接运行。需要重新生成时，在模型目录执行以下命令。ATC 需要与 CANN 匹配的编译环境。本次服务器使用 CANN 8.5.0 和系统 Python 3.10，后者通过 `PYTHONPATH` 找到编译所需的 NumPy 等依赖。可按当前容器调整该路径。

```bash
cd "$MODEL_DIR"
BUILD_DIR="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=-1 python tools/export_frozen_graph.py weights/weights "$BUILD_DIR"
source "$CANN_ENV"
ATC_SITE="${ATC_SITE:-$ENV_ROOT/shared/npu-m04-feature5/lib/python3.10/site-packages}"
PATH="/usr/bin:$PATH" PYTHONPATH="$ATC_SITE${PYTHONPATH:+:$PYTHONPATH}" atc \
  --framework=3 --model="$BUILD_DIR/teeth.pb" --output="$BUILD_DIR/teeth" \
  --soc_version=Ascend910B2C --precision_mode=force_fp32
cp "$BUILD_DIR/teeth.om" weights/weights/
```

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备，以及 `timing.json` 中的 `mean_forward_ms` 和样本数。迁移细节见 [npu_fit.md](npu_fit.md)。

使用 `--device cpu` 可运行原始 TensorFlow SavedModel作为基线。NPU 前向耗时统计同步执行的 `acl.mdl.execute`，输入输出拷贝单独发生在计时区间外。

### 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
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
| `$RUN_DIR/results.json` | `status=complete`。登记 `metrics.IoU` 和 `metrics["Mask AP@[.50:.95]"]`。需要时读取 AP50、AP75。原值为 0–1，按百分比登记时乘以 100。 |
| `$RUN_DIR/timing.json` | 读取 `mean_forward_ms`，单位为 ms/图，并核对 `sample_count`。 |
| `$RUN_DIR/environment.json` | 核对 `actual_device` 和精度，确保与本次启动配置对应。 |
| `$RUN_DIR/coco_bundle/manifest.json` | 核对 `metadata.dataset`、`metadata.splits`、`metadata.selected_source_samples`。全量登记须确认 `metadata.scope=full`，样本数与上表对应。 |

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-keras-cpu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `Teeth` 的 `author_fixed_holdout`，清单中共 11 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`Teeth/`

```text
Teeth/
  dataset_manifest.json
  evaluation_samples.jsonl
  images/
  masks/
```

本协议使用作者固定的 106–116 号样本。原始文件来自 [SerdarHelli 牙片数据集](https://huggingface.co/datasets/SerdarHelli/SegmentationOfTeethPanoramicXRayImages)。先按第 2 节创建并激活环境，然后安装 `pyarrow` 并下载 Parquet，按作者编号提取对应图像和标注。

```bash
python -m pip install pyarrow
mkdir -p "$SEG_DATA_ROOT/Teeth/source"
TEETH_PARQUET="$SEG_DATA_ROOT/Teeth/source/train-00000-of-00001-f8e051e737d32f09.parquet"
if ! test -s "$TEETH_PARQUET"; then
  TEETH_TMP="$(mktemp "$SEG_DATA_ROOT/Teeth/source/.teeth.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/datasets/SerdarHelli/SegmentationOfTeethPanoramicXRayImages/resolve/main/data/train-00000-of-00001-f8e051e737d32f09.parquet' --output "$TEETH_TMP" &&
    test -s "$TEETH_TMP" && mv "$TEETH_TMP" "$TEETH_PARQUET"
fi
SEG_DATA_ROOT="$SEG_DATA_ROOT" python - <<'PYEXTRACT'
import os
from pathlib import Path
import pyarrow.parquet as pq
root = Path(os.environ['SEG_DATA_ROOT']) / 'Teeth'
table = pq.read_table(root / 'source/train-00000-of-00001-f8e051e737d32f09.parquet')
indices = [17, 18, 5, 11, 2, 113, 36, 83, 102, 66, 9]
for directory in ('images', 'masks'):
    (root / directory).mkdir(parents=True, exist_ok=True)
for number, index in zip(range(106, 117), indices):
    record = table.slice(index, 1).to_pylist()[0]
    for field, directory in [('image', 'images'), ('label', 'masks')]:
        (root / directory / f'{number}.jpg').write_bytes(record[field]['bytes'])
PYEXTRACT
```

执行下列命令核对数据并生成索引。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYTEETH'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'Teeth'
rows = []
digest = hashlib.sha256()
for number in range(106, 117):
    name = str(number)
    assets = [{'path': f'images/{name}.jpg', 'role': 'image'},
              {'path': f'masks/{name}.jpg', 'role': 'ground_truth'}]
    for asset in assets:
        checksum = hashlib.sha256((root / asset['path']).read_bytes()).hexdigest()
        digest.update(f"{asset['path']} {checksum}\n".encode())
    rows.append({'sample_id': f'author_fixed_holdout:{name}', 'source_sample_id': name,
                 'split': 'author_fixed_holdout', 'assets': assets, 'metadata': {'author_image_id': number}})
assert digest.hexdigest() == '4e8c332b74b4fd1687c57498ce15701c2237b0d5b403ffb1afd5df60eac69b5b'
samples = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(samples)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'Teeth', 'sample_count': len(rows),
            'splits': [{'split': 'author_fixed_holdout', 'sample_count': len(rows)}],
            'sample_manifest_sha256': hashlib.sha256(samples).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('Teeth', len(rows), 'samples verified')
PYTEETH
```

已有数据可运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['Teeth']:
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

本模型使用 `seg-keras-cpu`，环境路径为 `$ENV_DIR`，共享范围为 共 7 个模型，见 [环境映射](../../environment/model_environment.csv)。记录的运行平台为 x86_64 Linux、Python 3.11、CANN 8.5.0 和 Ascend 910B。容器需预装 Python 3.11 和与驱动匹配的 CANN。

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
python -c 'import acl, numpy, PIL, onnx; print(numpy.__version__, PIL.__version__, onnx.__version__, "ACL import OK")'
```

首次创建时从 `910b/` 根目录执行以下命令，安装完成后执行上面的版本与设备检查。现有环境检查失败时，在移走旧环境后重建。

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
python3.11 -m venv --copies "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --index-url https://pypi.org/simple \
  -r "$PWD/segmentation/qiuchuangxin/Model/Narsil__pet-segmentation/requirements-npu.txt" \
  -r "$PWD/segmentation/qiuchuangxin/Model/onnx-community__BEN2-ONNX/requirements-npu.txt"
python -m pip install --index-url https://pypi.org/simple tensorflow==2.21.0 tf-keras==2.21.0
python -m pip check
python -c 'import acl, numpy, PIL, onnx; print(numpy.__version__, PIL.__version__, onnx.__version__, "ACL import OK")'
```

上述安装依赖公开包源和模型依赖清单。目标容器需要能访问包源，并提供对应 CPU 架构的 wheel。

### 3. 下载模型权重

从 [SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net](https://huggingface.co/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net) 获取 SavedModel 文件。已有文件直接复用。

```bash
WEIGHT="$MODEL_DIR/weights/weights/keras_metadata.pb"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/."
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/./.keras_metadata.pb.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/resolve/main/keras_metadata.pb' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
WEIGHT="$MODEL_DIR/weights/weights/saved_model.pb"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/."
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/./.saved_model.pb.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/resolve/main/saved_model.pb' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
WEIGHT="$MODEL_DIR/weights/weights/variables/variables.data-00000-of-00001"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/variables"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/variables/.variables.data-00000-of-00001.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/resolve/main/variables/variables.data-00000-of-00001' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
WEIGHT="$MODEL_DIR/weights/weights/variables/variables.index"
if ! test -s "$WEIGHT"; then
  mkdir -p "$MODEL_DIR/weights/weights/variables"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/variables/.variables.index.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/resolve/main/variables/variables.index' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

Ascend 推理需要 `weights/weights/teeth.om`。已有 OM 可直接复用，否则在加载 CANN 和激活环境后，从 `910b/` 根目录执行下列命令。ATC 需要可用的 CANN 编译依赖。

```bash
OM="$MODEL_DIR/weights/weights/teeth.om"
if ! test -s "$OM"; then
  BUILD_DIR="$(mktemp -d)"
  CUDA_VISIBLE_DEVICES=-1 python "$MODEL_DIR/tools/export_frozen_graph.py" "$MODEL_DIR/weights/weights" "$BUILD_DIR" &&
  atc --framework=3 --model="$BUILD_DIR/teeth.pb" --output="$BUILD_DIR/teeth" \
    --soc_version=Ascend910B2C --precision_mode=force_fp32 &&
  cp "$BUILD_DIR/teeth.om" "$OM"
fi
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset Teeth --split author_fixed_holdout \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
