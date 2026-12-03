#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${DOCLAYNET_A100_WORK:-/workspace/yolo11-document-layout-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SLUG=armaggheddon-yolo11-document-layout
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$WORK/detection/ldx/models/$SLUG"
DATASET=doclaynet-1.0.0-val
DATA="$WORK/dataset/$DATASET"
DATA_SRC="$BUCKET_ROOT/dataset/$DATASET"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"
RUN="$MODEL/result/a100_doclaynet_val_$STAMP"
BUCKET_RUN="$SRC/result/${RUN##*/}"
mkdir -p "$MODEL"/{inference,weights,result} "$DATA"
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L
mkdir -p "$SRC/result"
mkdir "$BUCKET_RUN"
printf '%s\n' "$RUN" > "$BUCKET_RUN/local_run_path.txt"

cp "$SRC/inference.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,layout_runtime}.py "$MODEL/inference/"
cp "$SRC/sources/runner_doclaynet.py" "$MODEL/inference/runner.py"
cp "$SRC/weights/"{yolo11n_doc_layout.pt,provenance.json} "$MODEL/weights/"
cp "$BUCKET_ROOT/detection/evaluate.py" "$SCORER"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$SCORER" "$DATA" "$DATA_SRC" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
import tempfile
from zipfile import ZipFile
import zlib

model, scorer, dataset, mounted = map(Path, sys.argv[1:])

def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()

assets = {
    "inference.py": "78fd69402c49e23debc7602817ec5b5fb032ebf566d25710f17f1eaae420baec",
    "inference/adapter.py": "587746e4f9a8097c9c4d02e2cab8d6dc6824691b5574092249c82fe46e595567",
    "inference/coco_output.py": "afd578d8e5fb5806c59012246976d17b8e03339d54bc6169b6daf9e5bc310cad",
    "inference/layout_runtime.py": "77b178d0f2d5a5dae80d55ecc81640608f23203358107ff3ebffa0fda4144041",
    "inference/runner.py": "9733f5a24044227f1fcc8dddde858a5d85ac901c0d37f03578b414b20423f906",
    "weights/yolo11n_doc_layout.pt": "3629fc7abe8cca55ff490e16cccad7a100cbd814881163258815513e0a37881f",
}
for name, expected in assets.items():
    assert sha256(model / name) == expected, f"Unexpected S5000 asset: {name}"
assert sha256(scorer) == "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"

archive = dataset / "doclaynet-1.0.0-val.zip"
archive_hash = "32eefdc66b5f4b41e81a9d81db79fe8f730afbc87aab520d1b845c66c488c41e"
if not archive.is_file() or sha256(archive) != archive_hash:
    print("Copying the verified DocLayNet validation archive from the mounted bucket.", flush=True)
    with tempfile.NamedTemporaryFile(dir=dataset, prefix=".doclaynet.", delete=False) as temp:
        partial = Path(temp.name)
    try:
        transfer_hash = hashlib.sha256()
        with (mounted / archive.name).open("rb") as src, partial.open("wb") as out:
            for data in iter(lambda: src.read(8 * 1024 * 1024), b""):
                out.write(data)
                transfer_hash.update(data)
        assert transfer_hash.hexdigest() == archive_hash
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)

(dataset / "images").mkdir(exist_ok=True)
(dataset / "annotations").mkdir(exist_ok=True)
with ZipFile(archive) as source:
    annotation_name = "annotations/instances.json"
    content = source.read(annotation_name)
    assert hashlib.sha256(content).hexdigest() == "eacd2ba2a32e6c2ebe2dc5ea1545f405d8461c46bba53e0c35d9c54fba0bcef6"
    (dataset / annotation_name).write_bytes(content)
    gt = json.loads(content)
    names = sorted(row["file_name"] for row in gt["images"])
    assert len(names) == len(set(names)) == 6489
    assert len(gt["annotations"]) == 99816 and len(gt["categories"]) == 11
    images_sha = hashlib.sha256()
    for name in names:
        assert Path(name).name == name and name.endswith(".png")
        member = source.getinfo(f"images/{name}")
        page = dataset / member.filename
        data = page.read_bytes() if page.is_file() and page.stat().st_size == member.file_size else b""
        if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
            data = source.read(member)
            page.write_bytes(data)
        images_sha.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    assert images_sha.hexdigest() == "2f4776990996445ecf546d57339f887be406a0f510cfa47a5eabbd10aaa5abf4"
print("DocLayNet 1.0.0 val verified: 6489 pages, 99816 boxes and 11 classes.", flush=True)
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
    'ultralytics==8.3.202' 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pycocotools==2.0.11'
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
assert ultralytics.__version__ == "8.3.202" and torchvision.extension._has_ops()
values = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(values).cuda().cpu().numpy(), values)
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
assert torchvision.ops.nms(boxes, torch.tensor([.9, .8]), .5).tolist() == [0]
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$DATA" --warmup 2 --limit 5 \
    --output-dir "$MODEL/result/.a100_smoke_$STAMP"
"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$DATA" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$SCORER" --run-dir "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - "$RUN" "$BUCKET_RUN" <<'PY'
from pathlib import Path
import json
import sys
import torch

run, bucket_run = map(Path, sys.argv[1:])
record = json.loads((run / "run.json").read_text())
scores = json.loads((run / "standardized_detection/metrics.json").read_text())
assert record["device"] == "cuda:0" and record["scope"] == "full"
assert scores["scope"]["completed_images"] == len(record["completed_image_ids"]) == 6489
assert scores["scope"]["categories"] == len(record["categories"]) == 11
assert record["dataset"] == "doclaynet-1.0.0-val" and record["timing"]["warmup_iterations"] == 20
assert record["annotations_sha256"] == "eacd2ba2a32e6c2ebe2dc5ea1545f405d8461c46bba53e0c35d9c54fba0bcef6"
summary = (
    f"Armaggheddon/yolo11-document-layout | {torch.cuda.get_device_name(0)} | DocLayNet 1.0.0 val\n"
    "6489 pages, 99816 boxes, 11 categories. FP32, 1280x1280 letterbox, batch 1, TF32 off.\n"
    "Confidence 0.001, CPU multi-label NMS IoU 0.7, max 300 boxes, COCOeval maxDets 100. 20 warmups excluded.\n"
    f"AP: {scores['metrics']['AP']:.6%}\n"
    f"AP50: {scores['metrics']['AP50']:.6%}\n"
    f"Mean synchronized forward: {record['timing']['average_forward_ms_per_image']:.6f} ms/image\n"
    f"Run directory: {run}\n"
    f"Bucket directory: {bucket_run}\n"
)
(run / "summary.txt").write_text(summary)
print(summary, end="")
PY

python3 - "$RUN" "$BUCKET_RUN" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

source, target = map(Path, sys.argv[1:])

def fingerprint(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return {"bytes": path.stat().st_size, "sha256": sha.hexdigest()}

files = {}
for original in sorted(source.rglob("*")):
    if not original.is_file():
        continue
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
assert "summary.txt" in files and "standardized_detection/metrics.json" in files
marker = target / "upload_complete.json"
contents = json.dumps({"status": "completed", "files": files}, indent=2) + "\n"
marker.write_text(contents, encoding="utf-8")
assert marker.read_text(encoding="utf-8") == contents
(source.parent / "latest_a100_run.txt").write_text(str(target) + "\n")
print(f"Saved and verified {len(files)} result files in {target}", flush=True)
PY
