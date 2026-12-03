#!/usr/bin/env bash
set -euo pipefail

# Resolve the bucket root relative to this script so other mount paths also work.
BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${ENOT_WORK:-/workspace/enot-visdrone-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SLUG=enot-autodl-yolov8s-visdrone
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
SNAPSHOT="$SRC/result/original_visdrone_20261127T114622_729125Z/evaluation_sources"
DATA_SRC="$BUCKET_ROOT/dataset/visdrone2019-det-val-enot"
MODEL="$WORK/detection/ldx/models/$SLUG"
DATA="$WORK/dataset/visdrone2019-det-val-enot"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
RUN="$MODEL/result/a100_visdrone_val_$STAMP"
mkdir -p "$MODEL/inference" "$MODEL/weights" "$MODEL/result" "$DATA/annotations"
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L

cp "$SNAPSHOT/inference_original.py" "$MODEL/"
cp "$SNAPSHOT/inference/"{adapter,coco_output,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{best.pt,args.yaml,config.json,source_manifest.json} "$MODEL/weights/"
cp "$SNAPSHOT/evaluate.py" "$SCORER"
cp "$DATA_SRC/"{VisDrone2019-DET-val.zip,dataset_manifest.json} "$DATA/"
cp "$DATA_SRC/annotations/instances.json" "$DATA/annotations/"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$DATA" "$SCORER" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

model, dataset, scorer = map(Path, sys.argv[1:])
def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch: {path}")

verify(model / "weights/best.pt", "53910cdfafd0065503ffeafdd41a1acecf892551d0ab971cfc2cb869836a4558")
verify(scorer, "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10")
verify(dataset / "annotations/instances.json", "45471cfd2bf36ad549eaa75d96fec8ce0613a23fdade85bb9b6a5a942247fc8e")
archive = dataset / "VisDrone2019-DET-val.zip"
verify(archive, "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9")
manifest = json.loads((dataset / "dataset_manifest.json").read_text())
gt = json.loads((dataset / "annotations/instances.json").read_text())
assert manifest["name"] == "VisDrone2019-DET" and manifest["split"] == "val"
assert len(gt["images"]) == 548 and len(gt["annotations"]) == 38759 and len(gt["categories"]) == 10
assert {row["category_id"] for row in gt["annotations"]} == set(range(1, 11))
images = dataset / "VisDrone2019-DET-val/images"
images.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as source:
    for image in gt["images"]:
        name = image["file_name"]
        assert Path(name).name == name and name.endswith(".jpg")
        (images / name).write_bytes(source.read(f"VisDrone2019-DET-val/images/{name}"))
print("Verified VisDrone2019-DET val: 548 images, 38759 GT, 10 classes.", flush=True)
PY

VENV="$WORK/.venv-cu118"
if [[ ! -x "$VENV/bin/python" ]]; then
    for candidate in python3.12 python3.11 python3.10 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys, ensurepip; assert (3, 10) <= sys.version_info[:2] <= (3, 12)' >/dev/null 2>&1; then
            "$candidate" -m venv "$VENV"
            break
        fi
    done
    if [[ ! -x "$VENV/bin/python" ]]; then
        echo "Python 3.10–3.12 and its venv package are required to create $VENV" >&2
        exit 1
    fi
fi
PYTHON="$VENV/bin/python"
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export DETECTION_ENV_READY="$MODEL" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$MODEL/result/.cache/ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"

pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install "$@"
}
pip_install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118'
printf '%s\n' 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' > "$WORK/framework_constraints.txt"
pip_install --index-url https://pypi.org/simple -c "$WORK/framework_constraints.txt" \
    'ultralytics==8.0.199' 'numpy==1.26.4' 'opencv-python==4.11.0.86' \
    'pycocotools==2.0.11' 'dill==0.3.8' 'setuptools==79.0.1'

if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    if [[ "$(id -u)" == 0 ]] && command -v apt-get >/dev/null; then
        apt-get update
        apt-get install -y libgl1 libglib2.0-0
    fi
    "$PYTHON" -c 'import cv2'
fi

"$PYTHON" - "$MODEL" "$DATA" <<'PY'
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

import torch
from pycocotools import mask

model, data = map(Path, sys.argv[1:])
sys.path.insert(0, str(model / "inference"))
from adapter import load

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
torch.set_num_threads(8)
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
gt = json.loads((data / "annotations/instances.json").read_text())
device = torch.device("cuda:0")
with TemporaryDirectory(prefix="preflight-", dir=model / "result") as scratch:
    cpu_stage, gpu_stage = Path(scratch) / "cpu", Path(scratch) / "cuda"
    cpu_stage.mkdir()
    gpu_stage.mkdir()
    cpu, _, prepare, _ = load(model, torch.device("cpu"), gt["categories"], cpu_stage, visdrone=True)
    gpu, classes, _, decode = load(model, device, gt["categories"], gpu_stage, visdrone=True)
    with torch.inference_mode():
        for index in [0, 199, 399]:
            image = gt["images"][index]
            tensor, shape = prepare(data / "VisDrone2019-DET-val/images" / image["file_name"])
            reference, prediction = cpu(tensor), gpu(tensor.to(device))
            actual, expected = prediction[0].cpu(), reference[0].cpu()
            torch.testing.assert_close(actual[:, :4], expected[:, :4], atol=0.05, rtol=1e-4)
            torch.testing.assert_close(actual[:, 4:], expected[:, 4:], atol=1e-4, rtol=1e-3)
            list(decode(prediction, shape, image))
    assert set(classes) == set(range(1, 11))
print("CPU/CUDA parity passed on 3 validation images.", torch.cuda.get_device_name(0), torch.__version__)
PY

"$PYTHON" -u "$MODEL/inference_original.py" --device cuda:0 --dataset "$DATA" --output-dir "$RUN"
"$PYTHON" -u "$SCORER" --run-dir "$RUN"
"$PYTHON" - "$RUN" "$MODEL" <<'PY'
from pathlib import Path
import json
import sys

run, model = map(Path, sys.argv[1:])
record = json.loads((run / "run.json").read_text())
scores = json.loads((run / "standardized_detection/metrics.json").read_text())
assert record["device"] == "cuda:0" and record["scope"] == "full"
assert scores["scope"]["completed_images"] == record["timing"]["actual_timed_images"] == 548
assert scores["scope"]["categories"] == 10
mean = record["timing"]["average_forward_ms_per_image"]
summary = (
    "ENOT-AutoDL/yolov8s_visdrone x2 | A100 | VisDrone2019-DET val (548 images)\n"
    f"AP: {scores['metrics']['AP']:.6%}\n"
    f"AP50: {scores['metrics']['AP50']:.6%}\n"
    f"Mean synchronized forward: {mean:.6f} ms/image\n"
    f"Run directory: {run}\n"
)
(run / "summary.txt").write_text(summary)
(model / "result/latest_a100_run.txt").write_text(str(run) + "\n")
print(summary, end="")
PY
