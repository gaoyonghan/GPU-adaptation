#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${ANIMEFACE_A100_WORK:-/workspace/animeface-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/fuyucchi-yolov8-animeface"
REFERENCE="$SRC/result/history/full_deepghs_v14raw_s5000"
DATASET=deepghs-anime-face-detection-v1.4-raw-valid
DATA="$WORK/data/anime_face_v14_raw_valid"
ARCHIVE="$WORK/data/$DATASET.zip"
RUN="$WORK/results/a100_animeface_$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"
mkdir -p "$WORK/model" "$WORK/reference/s5000" "$DATA"

exec 9>"$WORK/.a100-run.lock"
flock -x 9
cd "$WORK"
nvidia-smi -L

cp "$REFERENCE/evaluation_sources/"{run_animeface,animeface_runtime}.py .
cp "$REFERENCE/"{metrics,input_manifest}.json reference/s5000/
cp "$SRC/sources/"{report_a100.py,transfer_spec.json,requirements_a100.txt} .
cp "$SRC/weights/yolov8x6_animeface.pt" model/
sha256sum -c <<'SHA'
04f201e706b2a03c7e62eedf0e967b96b175d75ef80926ce43dbf94cdd8109d2  run_animeface.py
d5d24e918b81045769605270c50b8f256243a868181694e8110204020a6a2329  animeface_runtime.py
aa95d429282cde28f219140903f3fc5737572d7ed0b2da957f1cd4cfaa921938  reference/s5000/input_manifest.json
2b7c7234a164dc30fbafa54f5ef0ee75c617e642ac686ce87c843b2b5832b8b0  reference/s5000/metrics.json
f3cdc1a6266347322439fd9b3c8f5a1222668eb10c8adf00e17b28c48b95213c  model/yolov8x6_animeface.pt
9206b3ec2e9bad5e423cf952d979e2731dd7b75e0297b379d6960eb95bed6958  report_a100.py
4d5de584761c01881d834b70ccc875135ecfc1e335c7279e0f179b406cc2e7f1  transfer_spec.json
1e1734f2e690c64c4c1f6c9f17997d3852edd52a461c6898f6cc060a4dc295e8  requirements_a100.txt
SHA

verify_archive() {
    printf '%s  %s\n' '0513228954068b816c85f1116d08fb535222ebcfddc008156f32667f4f00d7c6' "$1" | sha256sum -c -
}
if [[ ! -f "$ARCHIVE" ]] || ! verify_archive "$ARCHIVE"; then
    cp "$BUCKET_ROOT/dataset/$DATASET/$DATASET.zip" "$ARCHIVE.partial"
    verify_archive "$ARCHIVE.partial"
    mv -- "$ARCHIVE.partial" "$ARCHIVE"
fi

unset PYTHONPATH PYTHONHOME
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python3 - "$ARCHIVE" "$DATA" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

archive, data = map(Path, sys.argv[1:])
with ZipFile(archive) as source:
    source.extractall(data)
ref = json.loads(Path("reference/s5000/input_manifest.json").read_text(encoding="utf-8"))
annotations = (data / "annotations.json").read_bytes()
assert hashlib.sha256(annotations).hexdigest() == ref["annotations_sha256"]
gt = json.loads(annotations)
assert gt["info"]["dataset_name"] == "deepghs/anime_face_detection v1.4-raw validation"
assert len(gt["images"]) == len(ref["images"]) == 1217 and len(gt["annotations"]) == 2947
for image in ref["images"]:
    path = data / "images" / image["file_name"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == image["sha256"], path
print("Verified deepghs/anime_face_detection v1.4-raw validation: 1217 images, 2947 face boxes.")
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
[[ -x "$PYTHON" ]] || { echo "Python 3.10–3.12 with venv is required." >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MPLBACKEND=Agg
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install "$@"
}
pip_install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118'
printf '%s\n' 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' > framework_constraints.txt
sed '/^ultralytics==/d' requirements_a100.txt > requirements_a100_runtime.txt
pip_install --index-url https://pypi.org/simple -c framework_constraints.txt \
    -r requirements_a100_runtime.txt 'packaging==25.0'
# The pinned headless wheel supplies cv2 for Ultralytics.
pip_install --index-url https://pypi.org/simple --no-deps "$(grep '^ultralytics==' requirements_a100.txt)"

"$PYTHON" - "$DATA" <<'PY'
from pathlib import Path
import json
import sys

import numpy as np
import torch
import torchvision
from pycocotools import mask
from animeface_runtime import ULTRALYTICS_VERSION, load_model, predictions, preprocess

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert ULTRALYTICS_VERSION == "8.1.9" and np.__version__ == "1.26.4"
assert torchvision.extension._has_ops()
boxes = torch.tensor([[0.0, 0.0, 5.0, 5.0]])
assert torchvision.ops.nms(boxes, torch.tensor([0.9]), 0.6).tolist() == [0]
data = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(data).cuda().cpu().numpy(), data)
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)

data = Path(sys.argv[1])
image = json.loads((data / "annotations.json").read_text(encoding="utf-8"))["images"][0]
torch.set_num_threads(8)
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, _ = load_model(Path("model/yolov8x6_animeface.pt"), torch.device("cuda:0"))
array, shape = preprocess(data / "images" / image["file_name"])
with torch.inference_mode():
    output = model(torch.from_numpy(array).cuda())
    assert output[0].shape == (1, 5, 34000) and torch.isfinite(output[0]).all().item()
    predictions(output, shape)
print("A100 FP32 preflight passed:", torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u run_animeface.py --device cuda:0 --output "$RUN"
"$PYTHON" report_a100.py --record "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"

"$PYTHON" - "$RUN" "$SRC/result" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

source, results = map(Path, sys.argv[1:])
assert source.name.startswith("a100_animeface_")


def fingerprint(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            size += len(block)
    return {"bytes": size, "sha256": sha.hexdigest()}


target = results / source.name
target.mkdir(parents=True)
files = {}
for original in sorted(path for path in source.rglob("*") if path.is_file()):
    relative = original.relative_to(source)
    output = target / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = fingerprint(original)
    for attempt in range(3):
        try:
            with original.open("rb") as reader, output.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
            if fingerprint(output) != expected:
                raise OSError(f"Bucket readback differs: {output}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    files[relative.as_posix()] = expected

marker = target / "upload_complete.json"
contents = json.dumps({"status": "completed", "files": files}, indent=2) + "\n"
marker.write_text(contents, encoding="utf-8")
assert marker.read_text(encoding="utf-8") == contents
(source.parent / "latest_a100_bucket_run.txt").write_text(str(target) + "\n")
print(f"Saved and verified {len(files)} result files in {target}", flush=True)
PY
