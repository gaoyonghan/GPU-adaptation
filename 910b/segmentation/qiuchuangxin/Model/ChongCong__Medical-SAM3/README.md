# ChongCong__Medical-SAM3

## 模型与评测方案

输入医学图像和文本提示，输出目标区域的二值掩码。 本项目验证的任务为 **医学文本/框提示分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| CVC-ClinicDB | `test` | 61 图像 |
| CHASE_DB1 | `test` | 8 图像 |

使用原 test 清单中的全部 61 对图像与标注，使用息肉文本提示 `Polyp`。

使用已发布的测试 Parquet 中的 8 对图像与标注，指定血管文本提示 `blood vessel`。

各数据集各自运行与评分，登记时注明数据集和划分。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

以下步骤在同一个 Bash 会话中执行。先进入本模型目录。

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/ChongCong__Medical-SAM3
```

### 1. 设置路径

使用现有数据、权重和共享环境。数据或环境单独挂载时调整对应变量。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="ChongCong__Medical-SAM3"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/ChongCong__Medical-SAM3"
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

权重和运行配置位于模型内的 `weights/`。数据默认从模型目录的 `../../../../dataset/segmentation` 读取。沿用数据子目录的 `dataset_manifest.json`、`evaluation_samples.jsonl` 和所引用的图像及标注。

一张 CVC-ClinicDB test 图像，使用文本提示 Polyp。CHASE_DB1 为可选的补充协议。

### 3. 单样本推理与评分

在模型目录运行。若数据独立挂载，将 `SEG_DATA_ROOT` 设为实际分割数据根的绝对路径。以下命令运行同一个模型的 NPU 推理、评测包导出和 CPU 评分，输出到新的独立目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CVC-ClinicDB --split test \
  --limit 1 --warmup 0 --result-dir "$RUN_DIR"
```

单独重算已有评测包时使用本模型的评分入口。

```bash
cd "$MODEL_DIR" &&
  python -B evaluate.py --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

在运行目录检查 `results.json` 的评分、`environment.json` 的执行设备以及 `timing.json` 的前向耗时和样本单位。迁移细节见 [npu_fit.md](npu_fit.md)。

### 4. 全量推理与评分

激活上文指定的环境后，在本模型目录运行。每条命令处理指定评测划分的全部样本，依次执行推理、评测包导出和评分。每次运行都会创建独立的 `result/run_full_910b.*` 目录。

### CVC-ClinicDB · test

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CVC-ClinicDB --split test \
  --warmup 0 --result-dir "$RUN_DIR"
```

### CHASE_DB1 · test

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CHASE_DB1 --split test \
  --warmup 0 --result-dir "$RUN_DIR"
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

各类区域的 AP 使用项目统一的区域定义和固定置信度，字段协议见 `protocol.ap`。

小样本用于现场验证运行链路。统计全量精度与延时使用同一次全量运行的评分、计时和评测包。

独立评分读取已有评测包，不重新执行模型前向；`--output` 指定的 `evaluated_results.json` 保存重算结果，验收重算指标时读取该文件。

## 无 AFS 的 Ascend 910B 推理复现

先进入本地检出的 `910b/` 根目录。以下命令均从该目录执行，变量和激活环境需要在同一个 Bash 会话中使用。

```bash
cd /path/to/GPU-adaptation/910b
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/ChongCong__Medical-SAM3"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
RESULT_ROOT="$MODEL_DIR/result"
```

### 1. 下载数据集

本模型使用 `CVC-ClinicDB` 的 `test`，清单中共 61 条样本；`CHASE_DB1` 的 `test`，清单中共 8 条样本。所需目录如下，同一数据集由使用它的模型共享。样本清单及其引用文件必须与评测协议一致。

`CVC-ClinicDB/`

```text
CVC-ClinicDB/
  dataset_manifest.json
  evaluation_samples.jsonl
  test/images/
  test/masks/
```
`CHASE_DB1/`

```text
CHASE_DB1/
  dataset_manifest.json
  evaluation_samples.jsonl
  official_test_files/
```

请从 [CVC-ClinicDB 数据集页面](https://polyp.grand-challenge.org/CVCClinicDB/) 手动下载数据，将本协议的 PNG 测试图像和标注分别放到 `910b/dataset/segmentation/CVC-ClinicDB/test/images/` 和 `910b/dataset/segmentation/CVC-ClinicDB/test/masks/`。CHASE_DB1 可从 [数据集页面](https://huggingface.co/datasets/MedOtter/CHASE_DB1) 手动获取，项目使用 Image_11 至 Image_14 的左右眼图像及两个标注，整理到 `910b/dataset/segmentation/CHASE_DB1/official_test_files/`。该发布页说明其掩码经过重新编码，以下校验将检查是否与项目文件一致。以下命令核对文件并生成索引。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYMED'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
ids = '100 111 114 117 136 158 160 164 169 175 179 190 2 207 209 213 219 23 252 253 273 279 293 311 315 327 330 333 335 345 346 356 370 38 40 400 408 412 419 421 422 429 439 442 467 47 476 48 480 481 489 498 514 565 585 610 69 70 83 90 91'.split()
datasets = {
    'CVC-ClinicDB': (ids, '1d3a5e2ba49f638f1dc16c9e60713b36dcbbb1a3bd5a1fcbb775f8be9a94467d'),
    'CHASE_DB1': ([f'Image_{number}{side}' for number in range(11, 15) for side in 'LR'], '069bcd9069afcd397e0ae57e2e0cf229a8d5f9fc845c44e384059d20f88eefb8'),
}
for name, (sample_ids, expected) in datasets.items():
    directory = root / name
    rows = []
    digest = hashlib.sha256()
    for sample_id in sorted(sample_ids):
        if name == 'CVC-ClinicDB':
            assets = [{'path': f'test/images/{sample_id}.png', 'role': 'image'},
                      {'path': f'test/masks/{sample_id}.png', 'role': 'mask'}]
        else:
            assets = [{'path': f'official_test_files/{sample_id}.jpg', 'role': 'image'},
                      {'path': f'official_test_files/{sample_id}_1stHO.png', 'role': 'mask'},
                      {'path': f'official_test_files/{sample_id}_2ndHO.png', 'role': 'mask_2ndHO'}]
        for asset in assets:
            checksum = hashlib.sha256((directory / asset['path']).read_bytes()).hexdigest()
            digest.update(f"{asset['path']} {checksum}\n".encode())
        rows.append({'sample_id': f'test:{sample_id}', 'source_sample_id': sample_id,
                     'split': 'test', 'assets': assets, 'metadata': {}})
    assert digest.hexdigest() == expected, name
    data = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
    (directory / 'evaluation_samples.jsonl').write_bytes(data)
    manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': name, 'sample_count': len(rows),
                'splits': [{'split': 'test', 'sample_count': len(rows)}],
                'sample_manifest_sha256': hashlib.sha256(data).hexdigest()}
    (directory / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(name, len(rows), 'samples verified')
PYMED
```

已有数据可运行以下检查，通过后跳过重复准备。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDATA'
import hashlib, json, os, tarfile
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT'])
for name in ['CVC-ClinicDB', 'CHASE_DB1']:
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

模型文件来自 [ChongCong/Medical-SAM3](https://huggingface.co/ChongCong/Medical-SAM3)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/checkpoint_2D.pt`

```bash
WEIGHT="$MODEL_DIR/weights/weights/checkpoint_2D.pt"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.checkpoint_2D.pt.XXXXXX")"
  curl --fail --location --retry 3 'https://huggingface.co/ChongCong/Medical-SAM3/resolve/main/checkpoint_2D.pt' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

模型还需要 SAM3 的 BPE 词表。已有文件时直接复用。

```bash
BPE="$MODEL_DIR/weights/test-code/source/assets/bpe_simple_vocab_16e6.txt.gz"
if ! test -s "$BPE"; then
  mkdir -p "$MODEL_DIR/weights/test-code/source/assets"
  BPE_TMP="$(mktemp "$MODEL_DIR/weights/test-code/source/assets/.bpe.XXXXXX")"
  curl --fail --location --retry 3 \
    https://github.com/facebookresearch/sam3/raw/refs/heads/main/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
    --output "$BPE_TMP" &&
    gzip -t "$BPE_TMP" && mv "$BPE_TMP" "$BPE"
fi
```

```text
weights/
  model.json  (966 bytes)
  runtime_dependencies.json  (499 bytes)
  test-code/source/LICENSE  (7353 bytes)
  test-code/source/assets/bpe_simple_vocab_16e6.txt.gz  (1356917 bytes)
  test-code/source/sam3/train/configs/medsam3_stage1_train_all_unified.yaml  (143099 bytes)
  weights/checkpoint_2D.pt  (10018775172 bytes)
```

### 4. 运行推理和评分

完成数据、环境和权重准备后，以下命令与本模型的 AFS 运行参数一致。单样本命令使用 `--limit 1`，全量命令省略限制。每次通过 `mktemp` 创建新的运行目录。`--stage full` 包含评分，推理成功后可用评分命令对当前评测包重算。

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CVC-ClinicDB --split test \
  --limit 1 --warmup 0 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CVC-ClinicDB --split test \
  --warmup 0 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

```bash
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision bf16 \
  --dataset-root "$SEG_DATA_ROOT" --dataset CHASE_DB1 --split test \
  --warmup 0 --result-dir "$RUN_DIR" &&
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

运行产物包括 `$RUN_DIR/results.json`、`$RUN_DIR/timing.json`、`$RUN_DIR/environment.json` 和 `$RUN_DIR/coco_bundle/`，重算指标写入 `$RUN_DIR/evaluated_results.json`。各数据集分别运行时，`RUN_DIR` 指向最近一次运行。任务、提示和指标口径见上文与 [npu_fit.md](npu_fit.md)。
