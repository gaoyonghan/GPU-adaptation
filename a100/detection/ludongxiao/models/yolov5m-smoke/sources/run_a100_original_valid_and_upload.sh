#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${SMOKE_A100_WORK:-/workspace/yolov5m-smoke-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
exec 9>"$WORK/.a100-run.lock"
flock -x 9

unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

PYTHON=''
: >"$WORK/runtime_probe.log"
for candidate in "${SMOKE_A100_PYTHON:-}" \
    "${TRAFFIC_A100_WORK:-/workspace/traffic-accident-a100}/.venv-cu118/bin/python" \
    "$WORK/.venv/bin/python" \
    /data/yolov5m_smoke/yolov5m-smoke-a100/.venv/bin/python \
    /workspace/enot-visdrone-a100/.venv-cu118/bin/python \
    "$(command -v python3 || true)"
do
    [[ -x "$candidate" ]] || continue
    printf 'Checking %s\n' "$candidate" >>"$WORK/runtime_probe.log"
    if "$candidate" - <<'PY' >>"$WORK/runtime_probe.log" 2>&1
from importlib.metadata import version
import cv2, numpy as np, torch
from PIL import Image, ImageDraw
from pycocotools import mask

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert np.__version__ == "1.26.4" and cv2.__version__ == "4.11.0"
assert version("pycocotools") == "2.0.11"
array = np.ones(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(array).cuda().cpu().numpy(), array)
binary_mask = np.ones((2, 2), dtype=np.uint8, order="F")
np.testing.assert_array_equal(mask.decode(mask.encode(binary_mask)), binary_mask)
print(torch.__version__, torch.cuda.get_device_name(0))
PY
    then
        PYTHON="$candidate"
        break
    fi
done
if [[ -z "$PYTHON" ]]; then
    printf 'Set SMOKE_A100_PYTHON to an existing compatible environment. See %s\n' "$WORK/runtime_probe.log" >&2
    exit 1
fi
printf 'Reusing A100 Python: %s\n' "$PYTHON"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/yolov5m-smoke/sources"
ASSET=original_validation_a100.zip
cp -- "$SRC/$ASSET" "$WORK/$ASSET"
printf '%s  %s\n' '93d50a2948df2bb648699c81d88d7f75772d550bbcf1364db636754758db748b' "$WORK/$ASSET" | sha256sum -c -
PROJECT="$WORK/protocol"
"$PYTHON" -m zipfile -e "$WORK/$ASSET" "$PROJECT"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
"$PYTHON" -u "$PROJECT/run_original_validation.py" "$WORK" "$BUCKET_ROOT" "$STAMP"
