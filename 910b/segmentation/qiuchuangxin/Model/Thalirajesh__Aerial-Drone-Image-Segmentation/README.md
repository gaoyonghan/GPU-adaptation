# Thalirajesh__Aerial-Drone-Image-Segmentation

## 模型与评测方案

输入图像，为每个像素预测类别。 本项目验证的任务为 **24类航拍语义**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| SemanticDrone | `public_holdout_seed42` | 80 图像 |

按排序后的图像编号用固定种子 42 从 400 张原图抽取 80 张作为项目评测子集。已发布权重的训练图范围仍需另行核对。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/Thalirajesh__Aerial-Drone-Image-Segmentation
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="Thalirajesh__Aerial-Drone-Image-Segmentation"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/Thalirajesh__Aerial-Drone-Image-Segmentation"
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

从模型目录读取 `weights/model.json` 和 `weights/weights/` 内的权重及处理器配置。评测使用 SemanticDrone 的 public_holdout_seed42 划分。数据根默认是 `../../../../dataset/segmentation`。独立挂载时将 `SEG_DATA_ROOT` 设为含有 `SemanticDrone/` 数据子目录的绝对路径。

在对应的数据子目录准备 `dataset_manifest.json`、`evaluation_samples.jsonl` 及其引用的文件。

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset SemanticDrone --split public_holdout_seed42 \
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
  --dataset-root "$SEG_DATA_ROOT" --dataset SemanticDrone --split public_holdout_seed42 \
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

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/Thalirajesh__Aerial-Drone-Image-Segmentation"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `SemanticDrone` 的 `public_holdout_seed42`，清单中共 80 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`SemanticDrone/`

```text
SemanticDrone/
  dataset_manifest.json
  evaluation_samples.jsonl
  images/
  masks/
  source_metadata/class_dict.csv
```

SemanticDrone 使用 400 张公开训练图像中的 seed 42 固定留出样本，并依赖类别颜色表。根据 [数据集主页](https://www.tugraz.at/index.php?id=22387) 的条件获取训练图像、语义标注和彩色类别表。数据集下载信息另列有 [申请表](https://docs.google.com/forms/d/e/1FAIpQLSfhqqdqoB-2c3S8FVq5YsToTExF-EQ4KFeUrYvEuylGSDX0kA/viewform)。数据集许可限制为非商业使用，使用前请阅读发布方的条款。

将下载文件解压到 `$SEG_DATA_ROOT/SemanticDrone/source/`，确保其中存在 `semantic_drone_dataset/training_set/`。以下命令整理训练图像、标注及类别表，后续索引命令会选出项目的 80 个样本并校验内容。

```bash
DRONE_SOURCE="$SEG_DATA_ROOT/SemanticDrone/source/semantic_drone_dataset/training_set"
test -d "$DRONE_SOURCE/images" &&
test -d "$DRONE_SOURCE/gt/semantic/label_images" &&
test -f "$DRONE_SOURCE/gt/semantic/class_dict.csv" &&
mkdir -p "$SEG_DATA_ROOT/SemanticDrone/images" "$SEG_DATA_ROOT/SemanticDrone/masks" "$SEG_DATA_ROOT/SemanticDrone/source_metadata" &&
cp -a "$DRONE_SOURCE/images/." "$SEG_DATA_ROOT/SemanticDrone/images/" &&
cp -a "$DRONE_SOURCE/gt/semantic/label_images/." "$SEG_DATA_ROOT/SemanticDrone/masks/" &&
cp -a "$DRONE_SOURCE/gt/semantic/class_dict.csv" "$SEG_DATA_ROOT/SemanticDrone/source_metadata/class_dict.csv"
```


将上述目录中的文件准备完成后，执行以下命令核对原始文件并生成该评测划分的索引。已有清单时可跳至后面的检查。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYINDEX'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'SemanticDrone'
entries = [
    ('000', 'public_holdout_seed42', [('images/000.jpg', 'image'), ('masks/000.png', 'mask')]),
    ('002', 'public_holdout_seed42', [('images/002.jpg', 'image'), ('masks/002.png', 'mask')]),
    ('011', 'public_holdout_seed42', [('images/011.jpg', 'image'), ('masks/011.png', 'mask')]),
    ('043', 'public_holdout_seed42', [('images/043.jpg', 'image'), ('masks/043.png', 'mask')]),
    ('053', 'public_holdout_seed42', [('images/053.jpg', 'image'), ('masks/053.png', 'mask')]),
    ('070', 'public_holdout_seed42', [('images/070.jpg', 'image'), ('masks/070.png', 'mask')]),
    ('071', 'public_holdout_seed42', [('images/071.jpg', 'image'), ('masks/071.png', 'mask')]),
    ('073', 'public_holdout_seed42', [('images/073.jpg', 'image'), ('masks/073.png', 'mask')]),
    ('078', 'public_holdout_seed42', [('images/078.jpg', 'image'), ('masks/078.png', 'mask')]),
    ('079', 'public_holdout_seed42', [('images/079.jpg', 'image'), ('masks/079.png', 'mask')]),
    ('081', 'public_holdout_seed42', [('images/081.jpg', 'image'), ('masks/081.png', 'mask')]),
    ('086', 'public_holdout_seed42', [('images/086.jpg', 'image'), ('masks/086.png', 'mask')]),
    ('092', 'public_holdout_seed42', [('images/092.jpg', 'image'), ('masks/092.png', 'mask')]),
    ('099', 'public_holdout_seed42', [('images/099.jpg', 'image'), ('masks/099.png', 'mask')]),
    ('102', 'public_holdout_seed42', [('images/102.jpg', 'image'), ('masks/102.png', 'mask')]),
    ('112', 'public_holdout_seed42', [('images/112.jpg', 'image'), ('masks/112.png', 'mask')]),
    ('119', 'public_holdout_seed42', [('images/119.jpg', 'image'), ('masks/119.png', 'mask')]),
    ('122', 'public_holdout_seed42', [('images/122.jpg', 'image'), ('masks/122.png', 'mask')]),
    ('126', 'public_holdout_seed42', [('images/126.jpg', 'image'), ('masks/126.png', 'mask')]),
    ('133', 'public_holdout_seed42', [('images/133.jpg', 'image'), ('masks/133.png', 'mask')]),
    ('146', 'public_holdout_seed42', [('images/146.jpg', 'image'), ('masks/146.png', 'mask')]),
    ('150', 'public_holdout_seed42', [('images/150.jpg', 'image'), ('masks/150.png', 'mask')]),
    ('153', 'public_holdout_seed42', [('images/153.jpg', 'image'), ('masks/153.png', 'mask')]),
    ('159', 'public_holdout_seed42', [('images/159.jpg', 'image'), ('masks/159.png', 'mask')]),
    ('188', 'public_holdout_seed42', [('images/188.jpg', 'image'), ('masks/188.png', 'mask')]),
    ('192', 'public_holdout_seed42', [('images/192.jpg', 'image'), ('masks/192.png', 'mask')]),
    ('207', 'public_holdout_seed42', [('images/207.jpg', 'image'), ('masks/207.png', 'mask')]),
    ('213', 'public_holdout_seed42', [('images/213.jpg', 'image'), ('masks/213.png', 'mask')]),
    ('214', 'public_holdout_seed42', [('images/214.jpg', 'image'), ('masks/214.png', 'mask')]),
    ('220', 'public_holdout_seed42', [('images/220.jpg', 'image'), ('masks/220.png', 'mask')]),
    ('222', 'public_holdout_seed42', [('images/222.jpg', 'image'), ('masks/222.png', 'mask')]),
    ('235', 'public_holdout_seed42', [('images/235.jpg', 'image'), ('masks/235.png', 'mask')]),
    ('252', 'public_holdout_seed42', [('images/252.jpg', 'image'), ('masks/252.png', 'mask')]),
    ('276', 'public_holdout_seed42', [('images/276.jpg', 'image'), ('masks/276.png', 'mask')]),
    ('277', 'public_holdout_seed42', [('images/277.jpg', 'image'), ('masks/277.png', 'mask')]),
    ('289', 'public_holdout_seed42', [('images/289.jpg', 'image'), ('masks/289.png', 'mask')]),
    ('294', 'public_holdout_seed42', [('images/294.jpg', 'image'), ('masks/294.png', 'mask')]),
    ('295', 'public_holdout_seed42', [('images/295.jpg', 'image'), ('masks/295.png', 'mask')]),
    ('298', 'public_holdout_seed42', [('images/298.jpg', 'image'), ('masks/298.png', 'mask')]),
    ('332', 'public_holdout_seed42', [('images/332.jpg', 'image'), ('masks/332.png', 'mask')]),
    ('338', 'public_holdout_seed42', [('images/338.jpg', 'image'), ('masks/338.png', 'mask')]),
    ('346', 'public_holdout_seed42', [('images/346.jpg', 'image'), ('masks/346.png', 'mask')]),
    ('351', 'public_holdout_seed42', [('images/351.jpg', 'image'), ('masks/351.png', 'mask')]),
    ('356', 'public_holdout_seed42', [('images/356.jpg', 'image'), ('masks/356.png', 'mask')]),
    ('363', 'public_holdout_seed42', [('images/363.jpg', 'image'), ('masks/363.png', 'mask')]),
    ('367', 'public_holdout_seed42', [('images/367.jpg', 'image'), ('masks/367.png', 'mask')]),
    ('372', 'public_holdout_seed42', [('images/372.jpg', 'image'), ('masks/372.png', 'mask')]),
    ('378', 'public_holdout_seed42', [('images/378.jpg', 'image'), ('masks/378.png', 'mask')]),
    ('388', 'public_holdout_seed42', [('images/388.jpg', 'image'), ('masks/388.png', 'mask')]),
    ('393', 'public_holdout_seed42', [('images/393.jpg', 'image'), ('masks/393.png', 'mask')]),
    ('406', 'public_holdout_seed42', [('images/406.jpg', 'image'), ('masks/406.png', 'mask')]),
    ('408', 'public_holdout_seed42', [('images/408.jpg', 'image'), ('masks/408.png', 'mask')]),
    ('409', 'public_holdout_seed42', [('images/409.jpg', 'image'), ('masks/409.png', 'mask')]),
    ('410', 'public_holdout_seed42', [('images/410.jpg', 'image'), ('masks/410.png', 'mask')]),
    ('426', 'public_holdout_seed42', [('images/426.jpg', 'image'), ('masks/426.png', 'mask')]),
    ('428', 'public_holdout_seed42', [('images/428.jpg', 'image'), ('masks/428.png', 'mask')]),
    ('438', 'public_holdout_seed42', [('images/438.jpg', 'image'), ('masks/438.png', 'mask')]),
    ('444', 'public_holdout_seed42', [('images/444.jpg', 'image'), ('masks/444.png', 'mask')]),
    ('445', 'public_holdout_seed42', [('images/445.jpg', 'image'), ('masks/445.png', 'mask')]),
    ('451', 'public_holdout_seed42', [('images/451.jpg', 'image'), ('masks/451.png', 'mask')]),
    ('458', 'public_holdout_seed42', [('images/458.jpg', 'image'), ('masks/458.png', 'mask')]),
    ('462', 'public_holdout_seed42', [('images/462.jpg', 'image'), ('masks/462.png', 'mask')]),
    ('479', 'public_holdout_seed42', [('images/479.jpg', 'image'), ('masks/479.png', 'mask')]),
    ('515', 'public_holdout_seed42', [('images/515.jpg', 'image'), ('masks/515.png', 'mask')]),
    ('518', 'public_holdout_seed42', [('images/518.jpg', 'image'), ('masks/518.png', 'mask')]),
    ('525', 'public_holdout_seed42', [('images/525.jpg', 'image'), ('masks/525.png', 'mask')]),
    ('535', 'public_holdout_seed42', [('images/535.jpg', 'image'), ('masks/535.png', 'mask')]),
    ('536', 'public_holdout_seed42', [('images/536.jpg', 'image'), ('masks/536.png', 'mask')]),
    ('537', 'public_holdout_seed42', [('images/537.jpg', 'image'), ('masks/537.png', 'mask')]),
    ('544', 'public_holdout_seed42', [('images/544.jpg', 'image'), ('masks/544.png', 'mask')]),
    ('561', 'public_holdout_seed42', [('images/561.jpg', 'image'), ('masks/561.png', 'mask')]),
    ('563', 'public_holdout_seed42', [('images/563.jpg', 'image'), ('masks/563.png', 'mask')]),
    ('565', 'public_holdout_seed42', [('images/565.jpg', 'image'), ('masks/565.png', 'mask')]),
    ('569', 'public_holdout_seed42', [('images/569.jpg', 'image'), ('masks/569.png', 'mask')]),
    ('572', 'public_holdout_seed42', [('images/572.jpg', 'image'), ('masks/572.png', 'mask')]),
    ('576', 'public_holdout_seed42', [('images/576.jpg', 'image'), ('masks/576.png', 'mask')]),
    ('584', 'public_holdout_seed42', [('images/584.jpg', 'image'), ('masks/584.png', 'mask')]),
    ('585', 'public_holdout_seed42', [('images/585.jpg', 'image'), ('masks/585.png', 'mask')]),
    ('592', 'public_holdout_seed42', [('images/592.jpg', 'image'), ('masks/592.png', 'mask')]),
    ('596', 'public_holdout_seed42', [('images/596.jpg', 'image'), ('masks/596.png', 'mask')])
]
rows = []
for sample_id, split, files in entries:
    rows.append({'sample_id': f'{split}:{sample_id}', 'source_sample_id': sample_id,
                 'split': split, 'assets': [{'path': path, 'role': role} for path, role in files], 'metadata': {}})
digest = hashlib.sha256()
for row in sorted(rows, key=lambda x: x['source_sample_id']):
    for asset in row['assets']:
        path = asset['path']
        checksum = hashlib.sha256((root / path).read_bytes()).hexdigest()
        digest.update(f"{path} {checksum}\n".encode())
assert digest.hexdigest() == '00ece6b5f440278f20a702802d2d38b25f3c88b3d229d4ad4b2cfd0bbd1e092f', '数据文件与项目评测集不一致'
sample_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
counts = {split: sum(row['split'] == split for row in rows) for split in sorted({row['split'] for row in rows})}
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'SemanticDrone', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': count} for split, count in counts.items()],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('SemanticDrone', len(rows), 'samples verified')
PYINDEX
```

已有数据运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['SemanticDrone']:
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

模型文件来自 [Thalirajesh/Aerial-Drone-Image-Segmentation](https://huggingface.co/Thalirajesh/Aerial-Drone-Image-Segmentation)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/model.safetensors`

```bash
WEIGHT="$MODEL_DIR/weights/weights/model.safetensors"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.model.safetensors.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/Thalirajesh/Aerial-Drone-Image-Segmentation/resolve/main/model.safetensors' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

```text
weights/
  model.json  (779 bytes)
  weights/config.json  (1936 bytes)
  weights/model.safetensors  (14907400 bytes)
  weights/preprocessor_config.json  (373 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset SemanticDrone --split public_holdout_seed42 \
  --limit 1 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset SemanticDrone --split public_holdout_seed42 \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
