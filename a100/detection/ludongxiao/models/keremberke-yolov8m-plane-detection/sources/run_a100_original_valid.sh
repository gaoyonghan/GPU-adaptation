#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${PLANE_WORK:-/workspace/plane-a100-original}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SLUG=keremberke-yolov8m-plane-detection
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
SNAPSHOT="$SRC/result/original_plane_valid_20261128T010926_025730Z/evaluation_sources"
DATA_SRC="$BUCKET_ROOT/dataset/overhead-plane-detector-v4-valid"
MODEL="$WORK/detection/ldx/models/$SLUG"
DATA="$WORK/dataset/overhead-plane-detector-v4-valid"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
RUN="$MODEL/result/a100_plane_valid_$STAMP"
mkdir -p "$MODEL/inference" "$MODEL/weights" "$MODEL/result" "$DATA"/{annotations,images}
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L

cp "$SNAPSHOT/inference_original.py" "$MODEL/"
cp "$SNAPSHOT/inference/"{adapter,coco_output,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{best.pt,config.json,source_manifest.json} "$MODEL/weights/"
cp "$SNAPSHOT/evaluate.py" "$SCORER"
cp "$DATA_SRC/"{valid.zip,dataset_manifest.json} "$DATA/"
cp "$DATA_SRC/annotations/instances.json" "$DATA/annotations/"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$DATA" "$SCORER" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

model, dataset, scorer = map(Path, sys.argv[1:])

def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")

verify(model / "weights/best.pt", "72e16d378a34b07487dafa423598b4e843e876cdf20d94e0ef8300e132ca7d0b")
verify(scorer, "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10")
annotation = dataset / "annotations/instances.json"
verify(annotation, "23cfaaed448823d54df299e2ded78a0916a1b06b28c678178c5ff9a06ab84714")
archive = dataset / "valid.zip"
verify(archive, "f217315602cc2977c69f8fcc3f14d8253e40eb5b3820b7378dcad79c7525954d")
manifest = json.loads((dataset / "dataset_manifest.json").read_text())
assert (manifest["name"], manifest["version"], manifest["split"]) == ("Overhead Plane Detector", 4, "valid")
gt = json.loads(annotation.read_text())
assert len(gt["images"]) == 50 and len(gt["annotations"]) == 45
assert {row["id"]: row["name"] for row in gt["categories"]} == {0: "planes"}
assert len({row["image_id"] for row in gt["annotations"]}) == 45
with ZipFile(archive) as source:
    for image in gt["images"]:
        name = image["file_name"]
        assert Path(name).name == name and name.endswith(".jpg")
        content = source.read(name)
        assert hashlib.sha256(content).hexdigest() == manifest["image_sha256"][name]
        (dataset / "images" / name).write_bytes(content)
print("Overhead Plane Detector v4 / valid verified: 50 images, 45 boxes, 5 negative images.")
PY

VENV="$WORK/.venv-py310-cu118"
if [[ ! -x "$VENV/bin/python" ]]; then
    if command -v python3.10 >/dev/null && python3.10 -c 'import venv, ensurepip' >/dev/null 2>&1; then
        python3.10 -m venv "$VENV"
    else
        BOOT="$WORK/.uv-bootstrap"
        if [[ ! -x "$BOOT/bin/uv" ]]; then
            python3 -m venv "$BOOT"
            env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
                PIP_CONFIG_FILE=/dev/null "$BOOT/bin/python" -m pip install \
                --index-url https://pypi.org/simple 'uv==0.9.5'
        fi
        export UV_PYTHON_INSTALL_DIR="$WORK/.python"
        export UV_CACHE_DIR="$WORK/.uv-cache"
        "$BOOT/bin/uv" --no-config venv --managed-python --python 3.10 --seed "$VENV"
    fi
fi
PYTHON="$VENV/bin/python"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version; print("Runtime Python:", sys.version)'
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export DETECTION_ENV_READY="$MODEL" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install "$@"
}
pip_install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118'
printf '%s\n' 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' > "$WORK/framework_constraints.txt"
pip_install --index-url https://pypi.org/simple -c "$WORK/framework_constraints.txt" \
    'ultralytics==8.0.21' 'numpy==1.26.4' 'opencv-python==4.11.0.86' \
    'pycocotools==2.0.11' 'setuptools==79.0.1'
if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    if [[ "$(id -u)" == 0 ]] && command -v apt-get >/dev/null; then
        apt-get update
        apt-get install -y libgl1 libglib2.0-0
    fi
    "$PYTHON" -c 'import cv2'
fi

"$PYTHON" -u - "$MODEL/inference_original.py" --device cuda:0 --dataset "$DATA" --warmup 20 --output-dir "$RUN" <<'PY'
from pathlib import Path
import json
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch
import torchvision

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops()
values = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(values).cuda().cpu().numpy(), values)
entry = Path(sys.argv[1])
model = entry.parent
# Ultralytics 8.0.21 reads its settings via Path.home() on import.
runtime_home = model / "result/.cache/runtime_home"
settings_dir = runtime_home / ".config/Ultralytics"
settings_dir.mkdir(parents=True, exist_ok=True)
(settings_dir / "settings.yaml").write_text(json.dumps(dict(
    datasets_dir=str(model.parents[3] / "dataset"), weights_dir=str(model / "weights"),
    runs_dir=str(model / "result"), sync=False, uuid=0, settings_version="0.0.1")))
with patch.object(Path, "home", return_value=runtime_home):
    import ultralytics
assert ultralytics.__version__ == "8.0.21"
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__, flush=True)
sys.argv = sys.argv[1:]
runpy.run_path(str(entry), run_name="__main__")
PY

"$PYTHON" -u "$SCORER" --run-dir "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - "$RUN" <<'PY'
from pathlib import Path
import json
import sys

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_text())
scores = json.loads((run / "standardized_detection/metrics.json").read_text())
assert record["device"] == "cuda:0" and record["scope"] == "full"
assert scores["scope"]["completed_images"] == record["timing"]["actual_timed_images"] == 50
assert scores["scope"]["categories"] == 1 and record["categories"] == [{"id": 0, "name": "planes"}]
summary = (
    "keremberke/yolov8m-plane-detection | A100 | Overhead Plane Detector v4 / valid\n"
    "50 images, 45 annotated boxes, 5 negative images; FP32, 640x640, batch 1\n"
    f"AP: {scores['metrics']['AP']:.6%}\n"
    f"AP50: {scores['metrics']['AP50']:.6%}\n"
    f"Mean synchronized forward: {record['timing']['average_forward_ms_per_image']:.6f} ms/image\n"
    f"Run directory: {run}\n"
)
(run / "summary.txt").write_text(summary)
(run.parent / "latest_a100_run.txt").write_text(str(run) + "\n")
print(summary, end="")
PY
