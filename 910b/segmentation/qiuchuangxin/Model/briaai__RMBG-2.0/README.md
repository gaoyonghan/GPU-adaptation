# briaai__RMBG-2.0

## 模型与评测方案

输入图像，输出目标前景区域。 本项目验证的任务为 **前景/背景分割**。

| 评测集 | 划分 | 样本范围 |
| --- | --- | --- |
| DIS5K | `DIS-TE1` · `DIS-TE2` · `DIS-TE3` · `DIS-TE4` | 2,000 图像 |

使用下表指定的公开划分。DIS-VD 是 470 张验证图，DIS-TE 是四个各 500 张的测试子集。

运行时从数据目录下的 `evaluation_samples.jsonl` 读取样本。划分来源和选取依据见同目录的 `dataset_manifest.json`。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分割任务](../../../README.md)

## 复用 AFS 资产

```bash
cd /data/lijianxu/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0
```

### 1. 设置路径

以下步骤在同一个 Bash 会话执行。命令在本模型目录运行。

```bash
# /data 是当前的 AFS 挂载路径。挂载位置变化时，将下方 /data 替换为实际挂载路径。
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="briaai__RMBG-2.0"
MODEL_DIR="/data/lijianxu/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0"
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

一张 DIS-TE1 图像。评测配置覆盖 DIS-TE1 至 DIS-TE4。

### 3. 单样本推理与评分

在模型目录运行。若数据独立挂载，将 `SEG_DATA_ROOT` 设为实际分割数据根的绝对路径。以下命令运行同一个模型的 NPU 推理、评测包导出和 CPU 评分，输出到新的独立目录。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_smoke_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K --split DIS-TE1 \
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

激活上文指定的环境后，在本模型目录执行。DIS5K 的 DIS-TE1 到 DIS-TE4 各有 500 张图。这条命令将四个划分共 2,000 张图纳入同一次运行，生成一份合并评分，使用所列四个测试划分的完整数据范围。

```bash
SEG_DATA_ROOT="$(cd "$SEG_DATA_ROOT" && pwd -P)"
mkdir -p "$RESULT_ROOT"
RUN_DIR="$(mktemp -d "$RESULT_ROOT/run_full_910b.XXXXXX")"
cd "$MODEL_DIR" &&
  python -B inference.py --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K \
  --split DIS-TE1 --split DIS-TE2 --split DIS-TE3 --split DIS-TE4 \
  --warmup 0 --result-dir "$RUN_DIR"
```

| 参数 | 作用 |
| --- | --- |
| `--stage full` | 依次执行推理、评测包导出和评分。 |
| `--device npu:0 --precision fp32` | 在容器内的逻辑卡 0 上使用 FP32 推理。 |
| `--dataset-root`、`--dataset DIS5K` | 指定分割数据根目录及其下的 DIS5K。数据挂载在其他位置时可设置 `SEG_DATA_ROOT`。 |
| 四个 `--split` | 选中全部 DIS-TE 测试子集。省略 `--limit` 时处理所选划分的全部样本。 |
| `--warmup 0` | 跳过额外的预热推理。 |
| `--result-dir "$RUN_DIR"` | 将产物写入本次创建的独立运行目录。 |

如需对已有评测包重新评分，将 `RUN_DIR` 指向对应的全量运行目录，在模型目录执行。单独评分的结果写入 `$RUN_DIR/evaluated_results.json`。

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

先进入从 GitHub 检出的仓库 `910b/` 根目录。以下所有命令均从该目录执行，并在同一个 Bash 会话中保留变量和环境。

```bash
cd /path/to/GPU-adaptation/910b
ROOT="$PWD"
MODEL_DIR="$PWD/segmentation/qiuchuangxin/Model/briaai__RMBG-2.0"
SEG_DATA_ROOT="$PWD/dataset/segmentation"
ENV_DIR="$PWD/env/qiuchuangxin/seg-pytorch-npu"
```

### 1. 下载数据集

本协议使用 DIS5K `DIS-TE1` 至 `DIS-TE4`，每个划分 500 对图像和掩码，共 2,000 对。`DIS-VD` 的 470 对不参与本次评分。两个 RMBG 模型共用此目录。数据存放在以下位置，DIS-VD 用于共用数据集的其他模型。

```text
dataset/segmentation/DIS5K/
├── dataset_manifest.json
├── evaluation_samples.jsonl
├── DIS-VD/{im,gt}/
├── DIS-TE1/{im,gt}/
├── DIS-TE2/{im,gt}/
├── DIS-TE3/{im,gt}/
└── DIS-TE4/{im,gt}/
```

从 [DIS5K 官方数据集下载页](https://github.com/xuebinqin/DIS#11-dis-dataset-v10-dis5k) 获取 DIS5K V1.0，解压后将 `DIS-VD`、`DIS-TE1` 至 `DIS-TE4` 放到 `$SEG_DATA_ROOT/DIS5K/`。每个子目录应包含 `im/` 图像与 `gt/` PNG 标注。已有数据可由多个模型共用。

整理完目录后生成索引并校验本项目使用的 2,470 对图像和标注。

```bash
SEG_DATA_ROOT="$SEG_DATA_ROOT" python3 - <<'PYDIS'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['SEG_DATA_ROOT']) / 'DIS5K'
expected = {'DIS-VD': 470, 'DIS-TE1': 500, 'DIS-TE2': 500, 'DIS-TE3': 500, 'DIS-TE4': 500}
rows = []
digest = hashlib.sha256()
for split in sorted(expected):
    images = sorted((root / split / 'im').glob('*.jpg'))
    assert len(images) == expected[split], (split, len(images))
    for image in images:
        name = image.stem
        assets = [{'path': f'{split}/im/{name}.jpg', 'role': 'image'},
                  {'path': f'{split}/gt/{name}.png', 'role': 'ground_truth'}]
        for asset in assets:
            checksum = hashlib.sha256((root / asset['path']).read_bytes()).hexdigest()
            digest.update(f"{asset['path']} {checksum}\n".encode())
        rows.append({'sample_id': f'{split}:{name}', 'source_sample_id': name,
                     'split': split, 'assets': assets, 'metadata': {}})
assert digest.hexdigest() == 'b5d6d8812dd8e2ffcca216dbcca98aa041b993b9b8589caabd50db95f0339752', 'DIS5K 文件与项目评测集不一致'
sample_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
(root / 'evaluation_samples.jsonl').write_bytes(sample_bytes)
manifest = {'schema_version': 'evaluation-dataset/v1', 'dataset_id': 'DIS5K', 'sample_count': len(rows),
            'splits': [{'split': split, 'sample_count': expected[split]} for split in sorted(expected)],
            'sample_manifest_sha256': hashlib.sha256(sample_bytes).hexdigest()}
(root / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('DIS5K', len(rows), 'samples verified')
PYDIS
```

已有数据运行下面的检查，通过后跳过重复下载。

已有数据时运行以下检查。它检查清单、样本数和清单中所有被引用文件，成功后可跳过数据准备。

```bash
DATASET_DIR="$SEG_DATA_ROOT/DIS5K" python3 - <<'PYDATA'
import json, os
from pathlib import Path
root = Path(os.environ['DATASET_DIR'])
manifest = json.loads((root / 'dataset_manifest.json').read_text())
rows = [json.loads(line) for line in (root / 'evaluation_samples.jsonl').read_text().splitlines() if line.strip()]
assert len(rows) == manifest['sample_count']
missing = [asset['path'] for row in rows for asset in row['assets'] if not (root / asset['path']).is_file()]
assert not missing, missing[:10]
print(root, len(rows), 'samples, referenced files present')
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
for line in (Path(os.environ['MODEL_DIR']) / 'requirements-npu.txt').read_text().splitlines():
    line = line.strip()
    if line and not line.startswith('#') and '==' in line:
        name, expected = line.split('==', 1)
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

首次下载前在模型页面登录并接受许可，然后运行 `read -rs HF_TOKEN` 将访问令牌读入当前 Bash 会话。模型文件来自 [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)，放在以下 `weights/` 相对路径。已有非空文件时直接复用，缺失时下载到临时文件，下载成功后再改名。

- `weights/model.safetensors`

```bash
WEIGHT="$MODEL_DIR/weights/weights/model.safetensors"
if test -s "$WEIGHT"; then
  printf '复用已有权重 %s\n' "$WEIGHT"
else
  mkdir -p "$MODEL_DIR/weights/weights"
  WEIGHT_TMP="$(mktemp "$MODEL_DIR/weights/weights/.model.safetensors.XXXXXX")"
  curl --fail --location --retry 3 -H "Authorization: Bearer $HF_TOKEN" \
    'https://huggingface.co/briaai/RMBG-2.0/resolve/main/model.safetensors' --output "$WEIGHT_TMP" &&
    test -s "$WEIGHT_TMP" && mv "$WEIGHT_TMP" "$WEIGHT"
fi
```

获取 token 的方法见 [Hugging Face 访问令牌说明](https://huggingface.co/docs/hub/security-tokens)。

```text
weights/
├── model.json
├── runtime_dependencies.json
├── weights/preprocessor_config.json
└── weights/
    ├── config.json
    └── model.safetensors
```

### 4. 运行推理和评分

单样本检查处理 DIS5K `DIS-TE1` 的 1 张图像，使用 NPU 逻辑卡 0、FP32、种子 42、4 个线程和零次预热。`full` 会执行推理、导出及评分。成功后可用 `evaluate.py` 独立重算评测包。

```bash
mkdir -p "$MODEL_DIR/result"
RUN_DIR="$(mktemp -d "$MODEL_DIR/result/run_smoke_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K --split DIS-TE1 \
  --limit 1 --warmup 0 --threads 4 --seed 42 --result-dir "$RUN_DIR" && \
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

全量运行将创建新的目录，并处理所选划分全部样本。每次复跑重新执行以下命令，以创建新的目录。

```bash
RUN_DIR="$(mktemp -d "$MODEL_DIR/result/run_full_910b.XXXXXX")"
python -B "$MODEL_DIR/inference.py" --stage full --device npu:0 --precision fp32 \
  --dataset-root "$SEG_DATA_ROOT" --dataset DIS5K --split DIS-TE1 --split DIS-TE2 --split DIS-TE3 --split DIS-TE4 \
  --warmup 0 --threads 4 --seed 42 --result-dir "$RUN_DIR" && \
python -B "$MODEL_DIR/evaluate.py" --environment current --bundle "$RUN_DIR/coco_bundle" \
  --output "$RUN_DIR/evaluated_results.json" --stop-on-error
```

结果位于 `$RUN_DIR/results.json`，运行设备位于 `$RUN_DIR/environment.json`，计时位于 `$RUN_DIR/timing.json`，评测包位于 `$RUN_DIR/coco_bundle/`，独立评分结果位于 `$RUN_DIR/evaluated_results.json`。指标及验收字段见上文，模型适配见 [npu_fit.md](npu_fit.md)。
