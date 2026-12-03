#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${HARDHAT_A100_WORK:-/workspace/hardhat-a100-original}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
exec 9>"$WORK/.a100-run.lock"
flock -x 9
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR="$WORK/.ultralytics_config"

PYTHON=''
: >"$WORK/runtime_probe.log"
for candidate in "${HARDHAT_A100_PYTHON:-}" \
    "${TRAFFIC_A100_WORK:-/workspace/traffic-accident-a100}/.venv-cu118/bin/python" \
    "$WORK/.venv/bin/python" \
    /workspace/enot-visdrone-a100/.venv-cu118/bin/python \
    /data/hardhat_a100/yolov8n-hard-hat-a100/.venv/bin/python \
    "$(command -v python3 || true)"
do
    [[ -x "$candidate" ]] || continue
    printf 'Checking %s\n' "$candidate" >>"$WORK/runtime_probe.log"
    if "$candidate" - <<'PY' >>"$WORK/runtime_probe.log" 2>&1
import sys
import cv2, matplotlib, numpy as np, PIL, pip, polars, psutil, requests, scipy, thop, torch, torchvision, yaml

assert sys.version_info >= (3, 10)
assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert np.__version__ == "1.26.4" and cv2.__version__ == "4.11.0"
array = np.ones(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(array).cuda().cpu().numpy(), array)
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device="cuda:0")
scores = torch.tensor([.9, .8], device="cuda:0")
assert torchvision.ops.nms(boxes, scores, .5).tolist() == [0]
print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
PY
    then
        PYTHON="$candidate"
        break
    fi
done
if [[ -z "$PYTHON" ]]; then
    printf 'Set HARDHAT_A100_PYTHON to an existing compatible CUDA environment. See %s\n' "$WORK/runtime_probe.log" >&2
    exit 1
fi
printf 'Reusing A100 Python: %s\n' "$PYTHON"

SOURCES="$BUCKET_ROOT/detection/ludongxiao/models/yolov8n-hard-hat-detection/sources"
stage_asset() {
    cp -- "$SOURCES/$1" "$WORK/$1"
    printf '%s  %s\n' "$2" "$WORK/$1" | sha256sum -c -
}
WHEEL=ultralytics-8.4.178-py3-none-any.whl
SUPPORT=hardhat-ultralytics-runtime-wheels.zip
PROTOCOL=hardhat-original-validation-a100.zip
stage_asset "$WHEEL" 58d5196acf903edc14119ee2700ea1e85d9d0c97662c16f648733d5f8177aa81
stage_asset "$SUPPORT" b2446c7caf4b8eaf05d14ed4d967eb5f68a8c9a44cac57a204d8e1a74fe099e6
stage_asset "$PROTOCOL" a623852b35cb92f104880db015418993c7743e1190812e007880be8c93708559
"$PYTHON" -m zipfile -e "$WORK/$SUPPORT" "$WORK/wheels"
"$PYTHON" -m zipfile -e "$WORK/$PROTOCOL" "$WORK/protocol"
support_wheels=("$WORK"/wheels/nvidia_ml_py-*.whl)
if "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
    support_wheels=("$WORK"/wheels/*.whl)
fi
env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_TARGET \
    PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install --no-index --no-deps \
    --upgrade --target "$WORK/.runtime" "$WORK/$WHEEL" "${support_wheels[@]}"
export PYTHONPATH="$WORK/.runtime"
"$PYTHON" - <<'PY'
import shutil
from matplotlib import font_manager
import ultralytics
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import SETTINGS, USER_CONFIG_DIR

assert ultralytics.__version__ == "8.4.178"
SETTINGS.update({"sync": False})
# Use the installed Matplotlib font for validation plots in an offline container.
font = USER_CONFIG_DIR / "Arial.ttf"
if not font.is_file():
    shutil.copyfile(font_manager.findfont("DejaVu Sans"), font)
PY
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
"$PYTHON" -u "$WORK/protocol/run_hardhat_original_validation.py" "$WORK" "$BUCKET_ROOT" "$STAMP"
