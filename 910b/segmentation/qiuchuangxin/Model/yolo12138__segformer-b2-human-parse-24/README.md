# yolo12138__segformer-b2-human-parse-24

## 模型与评测方案

输入人物图像，输出人体与服饰部件标签。原始模型定义 24 类，本项目使用 ATR 公共代理集的 15 类映射协议。 本项目验证的任务为 **24类人体解析**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| ATR | `author_seed42_holdout` | 107 图像 |

沿用已冻结的 107 张图。原评测按源数据行顺序、固定种子 42 和 0.6% 比例选取。该清单来自 SegFormer B2 Clothes 的作者协议，其他使用 ATR 的模型共用这批图作公开对照。运行时直接读取清单。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/yolo12138__segformer-b2-human-parse-24
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="yolo12138__segformer-b2-human-parse-24"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/yolo12138__segformer-b2-human-parse-24"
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

从模型目录读取 `weights/model.json` 和 `weights/weights/` 内的权重及处理器配置。评测使用 ATR 的 author_seed42_holdout 划分。数据根默认是 `../../../../dataset/segmentation`。独立挂载时将 `SEG_DATA_ROOT` 设为含有 `ATR/` 数据子目录的绝对路径。

在对应的数据子目录准备 `dataset_manifest.json`、`evaluation_samples.jsonl` 及其引用的文件。

ATR 是代理评测集。脚本把模型的 24 类输出映射到 15 个对照类别，输出的 mIoU 对应该映射。

### 3. 单样本推理与评分

在模型目录运行。输出包括 `results.json`、`timing.json` 和 `coco_bundle/`。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset ATR --split author_seed42_holdout \
  --limit 2 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。保留示例中的输出文件名 `evaluated_results.json`，评分器要求输出位于本模型的 `result/` 内。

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
  --dataset-root "$SEG_DATA_ROOT" --dataset ATR --split author_seed42_holdout \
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
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/yolo12138__segformer-b2-human-parse-24"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `ATR` 的 `author_seed42_holdout`，清单中共 107 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`ATR/`

```text
ATR/
  dataset_manifest.json
  evaluation_samples.jsonl
  JPEGImages/
  SegmentationClassAug/
```

ATR 原始数据见 [mattmdjaga/human_parsing_dataset](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset)。下载仓库中的两个 `data/train-*.parquet` 文件到 `910b/dataset/segmentation/ATR/source/`。先按第 2 节创建并激活环境，然后回到本节。以下命令使用已激活环境的 `pyarrow`，按项目保存的原始行号提取 107 对样本并校验。若环境中没有 `pyarrow`，先执行 `python -m pip install pyarrow`。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python - <<'PYATR'
import hashlib
import json
import os
from pathlib import Path
import pyarrow.parquet as pq
root = Path(os.environ['SEG_DATA_ROOT']) / 'ATR'
shards = sorted((root / 'source').glob('train-*.parquet'))
assert len(shards) == 2
tables = [pq.read_table(shard, columns=['image', 'mask']) for shard in shards]
assert sum(table.num_rows for table in tables) == 17706
selection = [
    (2796, '4565_1287'),
    (4505, '4565_2825'),
    (11394, 'dataset10k_4934'),
    (8674, '4565_549'),
    (4306, '4565_2646'),
    (811, '2500_1729'),
    (14180, 'dataset10k_7441'),
    (3130, '4565_1588'),
    (12560, 'dataset10k_5984'),
    (15699, 'dataset10k_8809'),
    (1032, '2500_1928'),
    (8132, 'dataset10k_1999'),
    (10928, 'dataset10k_4514'),
    (5954, '997_258'),
    (7314, 'dataset10k_1261'),
    (7556, 'dataset10k_148'),
    (11857, 'dataset10k_5350'),
    (9374, 'dataset10k_3115'),
    (196, '2500_1175'),
    (6201, '997_480'),
    (2874, '4565_1357'),
    (6035, '997_330'),
    (14072, 'dataset10k_7344'),
    (4834, '4565_3120'),
    (17683, 'fash_79'),
    (11172, 'dataset10k_4734'),
    (8564, 'dataset10k_2387'),
    (6475, '997_729'),
    (11906, 'dataset10k_5395'),
    (1353, '2500_2216'),
    (1207, '2500_2085'),
    (8801, 'dataset10k_260'),
    (5396, '4565_655'),
    (2146, '2500_701'),
    (7413, 'dataset10k_1350'),
    (15337, 'dataset10k_8483'),
    (12323, 'dataset10k_5770'),
    (2086, '2500_648'),
    (498, '2500_1447'),
    (1156, '2500_2039'),
    (11081, 'dataset10k_4652'),
    (8409, 'dataset10k_2247'),
    (11514, 'dataset10k_5041'),
    (2857, '4565_1341'),
    (10093, 'dataset10k_3763'),
    (7181, 'dataset10k_1141'),
    (2954, '4565_1429'),
    (4764, '4565_3058'),
    (16968, 'dataset10k_9951'),
    (8047, 'dataset10k_1921'),
    (2723, '4565_1220'),
    (15028, 'dataset10k_8204'),
    (15618, 'dataset10k_8736'),
    (17264, 'fash_318'),
    (1320, '2500_2187'),
    (2484, '4565_1005'),
    (1124, '2500_201'),
    (3691, '4565_2092'),
    (16619, 'dataset10k_9637'),
    (17504, 'fash_534'),
    (5512, '4565_76'),
    (5240, '4565_514'),
    (6525, '997_775'),
    (10484, 'dataset10k_4114'),
    (4135, '4565_2492'),
    (9075, 'dataset10k_2847'),
    (13258, 'dataset10k_6611'),
    (5710, '4565_938'),
    (16238, 'dataset10k_9294'),
    (9541, 'dataset10k_3266'),
    (3498, '4565_1919'),
    (12918, 'dataset10k_6305'),
    (7050, 'dataset10k_1023'),
    (9263, 'dataset10k_3015'),
    (6864, 'Multi_352'),
    (11084, 'dataset10k_4655'),
    (2454, '2500_98'),
    (1411, '2500_2269'),
    (12934, 'dataset10k_632'),
    (5872, '997_184'),
    (14110, 'dataset10k_7379'),
    (1441, '2500_2296'),
    (13304, 'dataset10k_6653'),
    (10086, 'dataset10k_3757'),
    (2170, '2500_723'),
    (16825, 'dataset10k_9822'),
    (10902, 'dataset10k_4491'),
    (11916, 'dataset10k_5403'),
    (16736, '4565_1670'),
    (5037, '4565_331'),
    (16725, 'dataset10k_9732'),
    (15628, 'dataset10k_8745'),
    (7682, 'dataset10k_1593'),
    (11999, 'dataset10k_5479'),
    (11762, 'dataset10k_5265'),
    (3557, '4565_1972'),
    (9885, 'dataset10k_3576'),
    (13911, 'dataset10k_72'),
    (13817, 'dataset10k_7114'),
    (6626, 'Multi_138'),
    (16245, 'dataset10k_930'),
    (507, '2500_1455'),
    (6489, '997_741'),
    (17133, 'fash_20'),
    (14892, 'dataset10k_8082'),
    (11985, 'dataset10k_5466'),
    (13824, 'dataset10k_7120')
]
(root / 'JPEGImages').mkdir(parents=True, exist_ok=True)
(root / 'SegmentationClassAug').mkdir(parents=True, exist_ok=True)
rows = []
checksums = {}
for index, name in selection:
    assets = [{'path': f'JPEGImages/{name}.jpg', 'role': 'image'},
              {'path': f'SegmentationClassAug/{name}.png', 'role': 'mask'}]
    for asset, field in zip(assets, ['image', 'mask']):
        first_rows = tables[0].num_rows
        table, row_index = (tables[0], index) if index < first_rows else (tables[1], index - first_rows)
        content = table[field][row_index].as_py()['bytes']
        assert content
        checksums[asset['path']] = hashlib.sha256(content).hexdigest()
        (root / asset['path']).write_bytes(content)
    rows.append({'sample_id': f'author_seed42_holdout:{name}', 'source_sample_id': name,
                 'split': 'author_seed42_holdout', 'assets': assets, 'metadata': {}})
digest = hashlib.sha256()
for row in sorted(rows, key=lambda x: x['source_sample_id']):
    for asset in row['assets']:
        digest.update(f"{asset['path']} {checksums[asset['path']]}\n".encode())
assert digest.hexdigest() == 'ca91084adbe1688477a07c8792cafbc08c781640ea43bdf1d56ce043518ac6c3', 'ATR 文件与项目数据不一致'
data = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(data)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'ATR', 'sample_count': len(rows),
            'splits': [{'split': 'author_seed42_holdout', 'sample_count': len(rows)}],
            'sample_manifest_sha256': hashlib.sha256(data).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('ATR', len(rows), 'samples verified')
PYATR
```

已有数据可运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['ATR']:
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

模型文件来自 [yolo12138/segformer-b2-human-parse-24](https://huggingface.co/yolo12138/segformer-b2-human-parse-24)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/model.safetensors`

```bash
WEIGHT="$MODEL_DIR/weights/weights/model.safetensors"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.model.safetensors.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/yolo12138/segformer-b2-human-parse-24/resolve/main/model.safetensors' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

```text
weights/
  model.json  (849 bytes)
  weights/config.json  (2177 bytes)
  weights/model.safetensors  (109511696 bytes)
  weights/preprocessor_config.json  (429 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset ATR --split author_seed42_holdout \
  --limit 2 --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset ATR --split author_seed42_holdout \
  --warmup 1 --threads 4 --seed 42 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
