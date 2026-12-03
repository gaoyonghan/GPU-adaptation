#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${TRAFFIC_A100_WORK:-/workspace/traffic-accident-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SLUG=enos-123-traffic-accident-detection-yolo11x
DATASET=roboflow-traffic-accident-detection-v1-val
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$WORK/detection/ldx/models/$SLUG"
DATA_SRC="$BUCKET_ROOT/dataset/$DATASET"
DATA="$WORK/dataset/$DATASET"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
RUN="$MODEL/result/a100_roboflow_v1_val_$STAMP"
mkdir -p "$MODEL"/{inference,weights,result} "$DATA"/{annotations,images}
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L

cp "$SRC/inference.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{epoch61.pt,source_manifest.json} "$MODEL/weights/"
cp "$BUCKET_ROOT/detection/evaluate.py" "$SCORER"
cp "$DATA_SRC/annotations/instances.json" "$DATA/annotations/"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$DATA_SRC" "$DATA" "$SCORER" <<'PY'
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

model, mounted, dataset, scorer = map(Path, sys.argv[1:])

def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")

verify(model / "weights/epoch61.pt", "ea56e358905e79e1451170e699b21ad774ca95e12034ae1ab1f7d09fd3619cae")
verify(scorer, "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10")
annotation = dataset / "annotations/instances.json"
verify(annotation, "f3177b812b53a3405b1f1705424e4c79e567b3d8b6508e95280bfc230556fdfe")
gt = json.loads(annotation.read_text())
names = sorted(row["file_name"] for row in gt["images"])
assert len(names) == len(set(names)) == 295
assert {row["id"]: row["name"] for row in gt["categories"]} == {1: "accident", 2: "vehicle"}
assert Counter(row["category_id"] for row in gt["annotations"]) == {1: 214, 2: 793}
image_digest = hashlib.sha256()
for name in names:
    assert Path(name).name == name
    content = (mounted / "images" / name).read_bytes()
    image_digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    (dataset / "images" / name).write_bytes(content)
assert image_digest.hexdigest() == "15ac43bf7afe3ad370eba28b80916f7bc7fa64f08fd48bb700873a2ea6c21682"
print("Traffic Accident Detection v1 / valid: 295 images and 1007 boxes verified.", flush=True)
PY

VENV="$WORK/.venv-cu118"
if [[ ! -x "$VENV/bin/python" ]]; then
    for candidate in python3.12 python3.11 python3.10 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys, ensurepip; assert (3, 10) <= sys.version_info[:2] <= (3, 12)' >/dev/null 2>&1; then
            "$candidate" -m venv "$VENV"
            break
        fi
    done
fi
PYTHON="$VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Install Python 3.10–3.12 and its venv package, then rerun." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export DETECTION_ENV_READY="$MODEL" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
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
    'ultralytics==8.4.21' 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pycocotools==2.0.11'
if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    if [[ "$(id -u)" == 0 ]] && command -v apt-get >/dev/null; then
        apt-get update
        apt-get install -y libgl1 libglib2.0-0
    fi
    "$PYTHON" -c 'import cv2'
fi

"$PYTHON" - <<'PY'
import numpy as np
import torch
import torchvision
import ultralytics
from pycocotools import mask

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert ultralytics.__version__ == "8.4.21" and torchvision.extension._has_ops()
values = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(values).cuda().cpu().numpy(), values)
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
assert torchvision.ops.nms(boxes, torch.tensor([.9, .8]), .5).tolist() == [0]
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$DATA" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$SCORER" --run-dir "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - "$RUN" <<'PY'
from pathlib import Path
import csv
import json
import math
import sys

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_text())
scores = json.loads((run / "standardized_detection/metrics.json").read_text())
assert record["device"] == "cuda:0" and record["scope"] == "full"
assert scores["scope"]["completed_images"] == len(record["completed_image_ids"]) == 295
assert scores["scope"]["categories"] == len(record["categories"]) == 2
with (run / "forward_timings.csv").open() as stream:
    timings = list(csv.DictReader(stream))
assert [int(row["image_id"]) for row in timings] == record["completed_image_ids"]
mean = 1000 * math.fsum(float(row["forward_seconds"]) for row in timings) / len(timings)
assert math.isclose(mean, record["timing"]["average_forward_ms_per_image"], abs_tol=1e-12)
summary = (
    "Enos-123/traffic-accident-detection-yolo11x | A100 | Traffic Accident Detection v1 / valid\n"
    "295 images, 1007 GT, 2 classes, FP32, 512x512, batch 1\n"
    f"AP: {scores['metrics']['AP']:.6%}\n"
    f"AP50: {scores['metrics']['AP50']:.6%}\n"
    f"Mean synchronized forward: {mean:.6f} ms/image\n"
    f"Run directory: {run}\n"
)
(run / "summary.txt").write_text(summary)
(run.parent / "latest_a100_run.txt").write_text(str(run) + "\n")
print(summary, end="")
PY
