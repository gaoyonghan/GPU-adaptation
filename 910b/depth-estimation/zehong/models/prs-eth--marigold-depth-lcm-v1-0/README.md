# marigold-depth-lcm-v1-0

[模型索引](../../README.md) · [共享环境说明](../../environment/README.md) · [任务说明](../../../README.md)

## 复用 AFS 资产

```bash
cd /data/lijianxu/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0
```

## 1. 填写路径

在同一个 Bash 会话中执行以下命令。项目整体换挂载时修改 PROJECT_ROOT。数据、权重、共享环境分别挂载时，修改 DATA_ROOT、WEIGHTS 或 ENV_ROOT。CONDA_SH 和 CANN_ENV 按当前容器中的实际安装位置修改。结果默认写入模型的 result/，也可把 RESULT_ROOT 改为其他可写目录。

```bash
PROJECT_ROOT="/data/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env/shared"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

TASK_DIR="$PROJECT_ROOT/depth-estimation"
MODEL_DIR="$TASK_DIR/zehong/models/prs-eth--marigold-depth-lcm-v1-0"
ENV_DIR="$ENV_ROOT/npu-m03-depth"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT"
RESULT_ROOT="$MODEL_DIR/result"
```

### 权重与评测输入

模型来源为 https://huggingface.co/prs-eth/marigold-depth-lcm-v1-0

在本模型目录准备权重与配置。必要文件包括 `weights/model_index.json`, `weights/scheduler`, `weights/text_encoder`, `weights/tokenizer`, `weights/unet`, `weights/vae`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset` |

## 2. 激活已有共享环境

模型使用 npu-m03-depth。在可见 910B 的容器中直接激活共享环境。

```bash
source "$CONDA_SH" &&
  source "$CANN_ENV" &&
  conda activate "$ENV_DIR"
```

在独立环境中安装依赖的步骤和对应清单见[共享环境说明](../../environment/README.md#3-安装依赖)。

## 3. 推理

下面的命令运行完整评测范围。做单样本检查时，在推理命令末尾添加 --max-samples 1。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" \
    --output-root "$RUN_DIR"
```

## 4. 评分

评分沿用当前 Bash 会话中的 RUN_DIR，读取本次推理保存的预测及数据协议。

```bash
python -B "$TASK_DIR/evaluate.py" --run-dir "$RUN_DIR"
```

评分读取保存的深度预测、数据协议与真实深度，输出 AbsRel、RMSE、Log10 和 delta 指标。尺度对齐、裁剪和深度范围按 prediction_type 与数据协议处理，详见任务 README。

## 5. 验收结果

在本次输出目录核对成功、跳过和失败样本数。用同一次全量运行的同一数据集登记以下指标，将 `<数据集>` 替换为实际键名，例如 `NYUv2`。

| 指标 | 结果文件与 JSON 字段 |
| --- | --- |
| AbsRel | `summary.json` → `datasets.<数据集>.metrics.abs_rel` |
| δ1 | `summary.json` → `datasets.<数据集>.metrics.delta1` |
| 平均前向耗时（ms/图） | `inference_summary.json` → `datasets.<数据集>.forward_ms_per_image`。评分后同值见 `summary.json` → `datasets.<数据集>.evaluation.forward_ms_per_image`。 |

## 无 AFS 的 Ascend 910B 深度估计复现

以下所有命令都从用户本地克隆的 `GPU-adaptation/910b/` 根目录执行。先将 `REPO_ROOT` 改为该仓库本地路径；之后在同一 Bash 会话中运行命令。

```bash
REPO_ROOT="$HOME/GPU-adaptation"
cd "$REPO_ROOT/910b"
MODEL_DIR="$PWD/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0"
DATASET_ROOT="$PWD/dataset"
ENV_DIR="$PWD/env/npu-m03-depth"
RUN_ROOT="$PWD/results/prs-eth--marigold-depth-lcm-v1-0"
```

### 模型及评分协议

此模型的推理入口接受 `KITTI, NYUv2, DIODE, Sintel`，以下示例使用 NYUv2 test。输出属于 **scale-and-shift-invariant depth（尺度与偏移不变深度），评分器在正深度空间估计尺度与偏移后评分。** 评分器按协议处理有效像素、范围和裁剪，报告 AbsRel、RMSE、Log10、δ1、δ2、δ3。完整范围为 NYUv2 test 清单的 654 张、KITTI 可配对的 projected ground truth、DIODE val indoor/outdoor、Sintel training/final。选择其他支持协议时改 `--dataset` 并使用独立的新输出目录。


### 获取并整理评测数据

本模型入口接受 `KITTI, NYUv2, DIODE, Sintel`。数据统一放在克隆仓库的 `910b/dataset/`，`--dataset-root` 指向该父目录。以下数据集要求人工申请、接受许可或登录下载时，按官方页面完成步骤，再将相应归档解压到 `$DATASET_ROOT/<数据集>/`。归档名会因下载渠道变化，先检查归档内容并保持表列相对层级。

| 协议 | 官方入口与划分 | 必须保留的文件结构 |
| --- | --- | --- |
| NYUv2 | [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)，申请并下载含同步 RGB 和深度标签的数据，人工完成页面许可和下载步骤。 | `NYUv2/filename_list_test.txt` 列出 654 个 test 样本。每行前两列分别是相对 `NYUv2/` 的 RGB 与深度路径，通常形如 `test/<scene>/rgb_<frame>.png`、`test/<scene>/depth_<frame>.png`。保留清单中的路径和大小写。`filled_*.png` 不用于评分。 |
| KITTI | [KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php) 下载对应日期 `image_02`，并从 [KITTI Depth Prediction Benchmark](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) 取得有 GT 的 benchmark 数据。页面要求的账户、使用条款和人工下载步骤必须完成。 | RGB 为 `KITTI/<date>/<drive>/image_02/data/<frame>.png`，GT 为 `KITTI/<drive>/proj_depth/groundtruth/image_02/<frame>.png`。推理扫描 GT 文件并据 drive 日期定位 RGB。按评分器采用 Eigen crop，深度范围 1e-5–80 m。 |
| DIODE | [DIODE 官方页面](https://diode-dataset.org/)，按许可申请并获取 validation indoor 与 outdoor 数据。 | 使用 `DIODE/val/indoors/` 和 `DIODE/val/outdoor/`。每个 RGB `.png` 必须有同目录同 stem 的 `_depth.npy` 和 `_depth_mask.npy`。本地布局核对为 771 个 val 样本。评分范围 0.6–350 m，并使用深度 mask。 |
| Sintel | [MPI Sintel](http://sintel.is.tue.mpg.de/)，按网站条款注册并下载 training 的 `final` 图像与 depth ground truth。 | `Sintel/training/final/<scene>/<frame>.png` 与 `Sintel/training/depth/<scene>/<frame>.dpt` 按相对路径配对，本地核对为 1064 帧。评分只读取 `final` 与 `depth`，不读取 clean、albedo、depth_viz 或测试划分，范围 1e-5–72 m。 |

从 `910b/` 根目录解压已通过官方获取流程的归档。把 `ARCHIVE` 设置为实际下载文件，把 `DATASET_NAME` 设为表中的目录名。确认归档内层级后，必要时移除多余顶层目录：

```bash
DATASET_NAME="NYUv2"
ARCHIVE="$HOME/Downloads/actual-downloaded-archive.tar.gz"
mkdir -p "$PWD/dataset/$DATASET_NAME"
python - "$ARCHIVE" "$PWD/dataset/$DATASET_NAME" <<'PY'
from pathlib import Path
import sys, tarfile, zipfile
archive = Path(sys.argv[1])
destination = Path(sys.argv[2])
if zipfile.is_zipfile(archive):
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)
elif tarfile.is_tarfile(archive):
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")
else:
    raise SystemExit(f"Unsupported archive format: {archive}")
PY
```

NYUv2 的 `test/` 必须只包含官方 654 张 test split。文件整理完后若尚无清单，可按 RGB/GT 同 stem 生成入口所需索引。命令会在缺文件或样本数不为 654 时失败，不会把全量数据误当 test：

```bash
python - <<'PY'
from pathlib import Path
root = Path.cwd() / "dataset/NYUv2"
rows = []
for image in sorted((root / "test").glob("**/rgb_*.png")):
    depth = image.with_name(image.name.replace("rgb_", "depth_", 1))
    if not depth.is_file():
        raise FileNotFoundError(depth)
    rows.append(f"{image.relative_to(root)} {depth.relative_to(root)}")
if len(rows) != 654:
    raise SystemExit(f"Expected the standard 654-image NYUv2 test split, found {len(rows)}")
(root / "filename_list_test.txt").write_text("
".join(rows) + "
")
print(f"Wrote {len(rows)} NYUv2 test pairs")
PY
```

跳过下载前，须检查所选划分与入口布局匹配。下列检查统计 NYUv2 test 清单配对，DIODE RGB/depth/mask 配对和 Sintel final/depth 配对。KITTI 应确认每个 GT drive 均有日期层级下同名 RGB：

```bash
python - <<'PY'
from pathlib import Path
root = Path.cwd() / "dataset"
nyu = root / "NYUv2"
if nyu.exists():
    rows = [line.split() for line in (nyu / "filename_list_test.txt").read_text().splitlines() if line.strip()]
    missing = [(r[0], r[1]) for r in rows if not (nyu / r[0]).is_file() or not (nyu / r[1]).is_file()]
    print(f"NYUv2 test samples={len(rows)} missing_pairs={len(missing)}")
    if len(rows) != 654 or missing:
        raise SystemExit("NYUv2 test data does not match the required 654 RGB/GT pairs")
diode = root / "DIODE" / "val"
if diode.exists():
    images = list(diode.glob("**/*.png"))
    missing = [p for p in images if not p.with_name(p.stem + "_depth.npy").is_file() or not p.with_name(p.stem + "_depth_mask.npy").is_file()]
    print(f"DIODE val images={len(images)} missing_depth_or_mask={len(missing)}")
    if len(images) != 771 or missing:
        raise SystemExit("DIODE val data is incomplete or has the wrong sample range")
kitti = root / "KITTI"
if kitti.exists():
    gt_files = sorted(kitti.glob("**/proj_depth/groundtruth/image_02/*.png"))
    missing = []
    for gt in gt_files:
        drive = gt.parents[3].name
        date = drive.split("_drive_", 1)[0]
        rgb = kitti / date / drive / "image_02" / "data" / gt.name
        if not rgb.is_file():
            missing.append(str(rgb))
    print(f"KITTI projected GT samples={len(gt_files)} missing_rgb={len(missing)}")
    if not gt_files or missing:
        raise SystemExit("KITTI GT and raw RGB files do not form complete pairs")
sintel = root / "Sintel" / "training"
if sintel.exists():
    images = list((sintel / "final").glob("**/*.png"))
    missing = [p for p in images if not (sintel / "depth" / p.relative_to(sintel / "final")).with_suffix(".dpt").is_file()]
    print(f"Sintel training/final images={len(images)} missing_depth={len(missing)}")
    if len(images) != 1064 or missing:
        raise SystemExit("Sintel training/final data is incomplete or has the wrong sample range")
PY
```


### 创建或复用共享环境

环境 ID 为 `npu-m03-depth`，Python 3.11.16，CANN 8.5.0，目标架构 x86_64 Ascend 910B。该环境组供本仓库 22 个深度模型共用。安装与驱动匹配的 CANN 后，在 `910b/` 根目录创建虚拟环境。公开清单位于 `environments/npu-m03-depth/requirements.txt`，固定 PyTorch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu 等版本。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
BASE_PYTHON="$(command -v python3.11)"
"$BASE_PYTHON" -c 'import sys; assert sys.version_info[:3] == (3,11,16), sys.version'
"$BASE_PYTHON" -m venv --copies "$PWD/env/npu-m03-depth"
source "$PWD/env/npu-m03-depth/bin/activate"
python -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --no-deps -r "$PWD/environments/npu-m03-depth/requirements.txt"
python -m pip check
python -c 'import sys, torch, torch_npu, torchvision; print(sys.version); print(torch.__version__, torch_npu.__version__, torchvision.__version__); assert torch.npu.is_available(); x=torch.ones(2,device="npu:0"); assert (x+1).sum().item()==4; print("NPU count",torch.npu.device_count())'
```

已有环境可通过 `source "$PWD/env/npu-m03-depth/bin/activate"` 复用，再运行 `pip check`、包导入和 NPU 运算检查。环境映射描述已有共享主机状态，不代表其他机器已完成安装。


### 准备模型权重与辅助资产

模型来源为 `prs-eth/marigold-depth-lcm-v1-0`。资产清单未固定上游修订，模型卡上的文件版本可能随上游更新。请打开模型卡的 Files and versions 页面，下载下列文件。权重、配置和处理器文件的路径相对于 `weights/`，名称与大小写必须一致。 [Hugging Face 模型卡](https://huggingface.co/prs-eth/marigold-depth-lcm-v1-0)

将下载完成的文件放到本地检出目录 `depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/weights/`，并保持以下层级。权重文件大小为本机资产清单中的字节数，可用于检查是否下载完整。

```text
model_index.json  (533 bytes)
scheduler/scheduler_config.json  (568 bytes)
text_encoder/config.json  (633 bytes)
text_encoder/model.fp16.safetensors  (680820392 bytes)
text_encoder/model.safetensors  (1361597016 bytes)
text_encoder/pytorch_model.bin  (1361679905 bytes)
text_encoder/pytorch_model.fp16.bin  (680899947 bytes)
tokenizer/merges.txt  (524619 bytes)
tokenizer/special_tokens_map.json  (460 bytes)
tokenizer/tokenizer_config.json  (824 bytes)
tokenizer/vocab.json  (1059962 bytes)
unet/config.json  (1852 bytes)
unet/diffusion_pytorch_model.bin  (3463980773 bytes)
unet/diffusion_pytorch_model.fp16.bin  (1732130133 bytes)
unet/diffusion_pytorch_model.fp16.safetensors  (1731927776 bytes)
unet/diffusion_pytorch_model.safetensors  (3463772592 bytes)
vae/config.json  (611 bytes)
vae/diffusion_pytorch_model.bin  (334715313 bytes)
vae/diffusion_pytorch_model.fp16.bin  (167405651 bytes)
vae/diffusion_pytorch_model.fp16.safetensors  (167335342 bytes)
vae/diffusion_pytorch_model.safetensors  (334643276 bytes)
```

本地目录同时包含 FP32 和 FP16 的 `.bin` 与 `.safetensors` 版本。上表按现有目录逐项列出，文件较大。

仓库中的 `weights/README.md` 是资产说明文件，可保留。

已下载的文件可用下面的命令检查大小并计算 SHA256。仅当文件列表和大小与上表相符时继续；若上游版本不同，需核对模型卡和对应修订。

```bash
WEIGHTS="$PWD/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/weights"
python - "$WEIGHTS" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = {
    'model_index.json': 533,
    'scheduler/scheduler_config.json': 568,
    'text_encoder/config.json': 633,
    'text_encoder/model.fp16.safetensors': 680820392,
    'text_encoder/model.safetensors': 1361597016,
    'text_encoder/pytorch_model.bin': 1361679905,
    'text_encoder/pytorch_model.fp16.bin': 680899947,
    'tokenizer/merges.txt': 524619,
    'tokenizer/special_tokens_map.json': 460,
    'tokenizer/tokenizer_config.json': 824,
    'tokenizer/vocab.json': 1059962,
    'unet/config.json': 1852,
    'unet/diffusion_pytorch_model.bin': 3463980773,
    'unet/diffusion_pytorch_model.fp16.bin': 1732130133,
    'unet/diffusion_pytorch_model.fp16.safetensors': 1731927776,
    'unet/diffusion_pytorch_model.safetensors': 3463772592,
    'vae/config.json': 611,
    'vae/diffusion_pytorch_model.bin': 334715313,
    'vae/diffusion_pytorch_model.fp16.bin': 167405651,
    'vae/diffusion_pytorch_model.fp16.safetensors': 167335342,
    'vae/diffusion_pytorch_model.safetensors': 334643276,
}
problems = []
for relative, size in expected.items():
    file = root / relative
    if not file.is_file():
        problems.append(f"missing: {relative}")
    elif file.stat().st_size != size:
        problems.append(f"size mismatch: {relative}, got {file.stat().st_size}, expected {size}")
if problems:
    raise SystemExit("\n".join(problems))
print(f"Checked {len(expected)} files under {root}")
PY
find "$WEIGHTS" -type f ! -path '*/.cache/*' ! -name README.md -print0 | sort -z | xargs -0 sha256sum
```

### 冒烟、全量推理及评分

下面命令使用入口确实支持的 `--max-samples 1` 冒烟。先在同一 shell 加载 CANN 并激活环境。冒烟和全量使用各自新建且尚不存在的结果目录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV_DIR/bin/activate"
mkdir -p "$RUN_ROOT"
python -B "$MODEL_DIR/inference.py" --weights "$MODEL_DIR/weights" --dataset-root "$DATASET_ROOT" --dataset NYUv2 --steps 1 --ensemble 1 --max-samples 1 --output-root "$RUN_ROOT/smoke"
python -B "$PWD/depth-estimation/evaluate.py" --run-dir "$RUN_ROOT/smoke" --dataset-root "$DATASET_ROOT"
```

冒烟通过后运行完整 NYUv2 test 并评分。省略 `--max-samples` 后，推理入口处理该协议的完整清单或目录扫描范围。

```bash
python -B "$MODEL_DIR/inference.py" --weights "$MODEL_DIR/weights" --dataset-root "$DATASET_ROOT" --dataset NYUv2 --output-root "$RUN_ROOT/full"
python -B "$PWD/depth-estimation/evaluate.py" --run-dir "$RUN_ROOT/full" --dataset-root "$DATASET_ROOT"
```

检查 `inference_output.json` 的完成状态、`inference_summary.json` 和 `<数据集>/inference_records.csv` 的实际样本数、预测文件以及评分摘要中的成功/跳过/失败数。全量 NYUv2 应为 654 张。推理目录包含 `evaluation_config.json`、`inference_output.json`、`inference_summary.json`、`<数据集>/inference_records.csv` 与 `<数据集>/raw_predictions/` 预测。评分生成 `summary.json`、`summary.csv`、`per_image_metrics.csv` 和数据集摘要。`forward_ms_per_image` 是单图模型前向均值；`stage1_dataset_seconds` 是数据集推理耗时；评分时长在评分摘要的 `evaluation` 字段。旧结果配置若指向其它数据根，评分时传入 `--dataset-root "$DATASET_ROOT"`。
