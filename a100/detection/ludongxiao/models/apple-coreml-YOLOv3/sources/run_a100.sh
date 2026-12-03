#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${APPLE_YOLOV3_A100_WORK:-/workspace/apple-coreml-yolov3-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
mkdir -p "$WORK" "$COCO"
WORK="$(cd -- "$WORK" && pwd -P)"
COCO="$(cd -- "$COCO" && pwd -P)"
SLUG=apple-coreml-YOLOv3
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$WORK/detection/ldx/models/$SLUG"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"
RUN="$MODEL/result/a100_coco2017_val_$STAMP"
BUCKET_RUN="$SRC/result/${RUN##*/}"
mkdir -p "$MODEL/inference" "$MODEL/weights" "$MODEL/result"
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L
mkdir -p "$SRC/result"
mkdir "$BUCKET_RUN"
printf '%s\n' "$RUN" > "$BUCKET_RUN/local_run_path.txt"

cp "$SRC/inference.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,runner,coreml_yolov3_torch,run_yolov3}.py "$MODEL/inference/"
cp "$SRC/weights/YOLOv3.mlmodel" "$MODEL/weights/"
cp "$BUCKET_ROOT/detection/evaluate.py" "$SCORER"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$SCORER" "$COCO" "$BUCKET_ROOT/dataset/COCO2017" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile
from zipfile import ZipFile
import zlib

model, scorer, coco, mounted_dataset = map(Path, sys.argv[1:])

def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()

def verify(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"SHA256 mismatch: {path}")

assets = {
    "inference.py": "85b01beda3ebc8df77d22340736a94e3a97c35a692149c2cdf5aa324507bd3ad",
    "inference/adapter.py": "e06cb3a72bbcd2d2a3b3ac4f7d9732d405c04f5a2438cbaf4317edcf7211f1b0",
    "inference/coco_output.py": "afd578d8e5fb5806c59012246976d17b8e03339d54bc6169b6daf9e5bc310cad",
    "inference/coreml_yolov3_torch.py": "b43425f81ccfd30eacd4883cbaa9aaf247d71518ae18fc84236c435dca476396",
    "inference/run_yolov3.py": "d757ba5aeb437859596a4f3a42479d3e0930f8a561e95dc6ba6caf8ae6ca560e",
    "inference/runner.py": "ae5f68a19c72327555b7a8eb0908c8a17421a84f0983c3b3db381dcdc324ac35",
    "weights/YOLOv3.mlmodel": "7fea1f2b83b303e7fc6acf08c05a062793229de474587da336d8724e5bf16e38",
}
for name, expected in assets.items():
    verify(model / name, expected)
verify(scorer, "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10")
archives = coco / "archives"
archives.mkdir(exist_ok=True)

def stage_archive(name, sha256):
    for candidate in (archives / name, coco / name):
        if candidate.is_file() and digest(candidate) == sha256:
            return candidate
    target = archives / name
    print(f"Copying {name} from the mounted bucket", flush=True)
    with tempfile.NamedTemporaryFile(dir=archives, prefix=f".{name}.", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        shutil.copyfile(mounted_dataset / name, partial)
        verify(partial, sha256)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target

annotation = coco / "annotations/instances_val2017.json"
annotation_hash = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
if not annotation.is_file() or digest(annotation) != annotation_hash:
    labels_archive = stage_archive(
        "annotations_trainval2017.zip", "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268")
    annotation.parent.mkdir(exist_ok=True)
    with ZipFile(labels_archive) as source:
        annotation.write_bytes(source.read("annotations/instances_val2017.json"))
verify(annotation, annotation_hash)
gt = json.loads(annotation.read_text())
assert (len(gt["images"]), len(gt["categories"]), len(gt["annotations"])) == (5000, 80, 36781)
images_archive = stage_archive("val2017.zip", "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05")
(coco / "val2017").mkdir(exist_ok=True)
with ZipFile(images_archive) as source:
    for image in gt["images"]:
        name = image["file_name"]
        assert Path(name).name == name and name.endswith(".jpg")
        entry = source.getinfo(f"val2017/{name}")
        target = coco / entry.filename
        if (not target.is_file() or target.stat().st_size != entry.file_size
                or zlib.crc32(target.read_bytes()) != entry.CRC):
            target.write_bytes(source.read(entry))
print("COCO2017 val2017 verified: 5000 images, 80 categories, 36781 annotations.", flush=True)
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
        echo "Install Python 3.10–3.12 with its venv package to create $VENV." >&2
        exit 1
    fi
fi
PYTHON="$VENV/bin/python"
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 DETECTION_ENV_READY="$MODEL"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install "$@"
}
pip_install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118'
printf '%s\n' 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' > "$WORK/framework_constraints.txt"
pip_install --index-url https://pypi.org/simple -c "$WORK/framework_constraints.txt" \
    'coremltools==9.0' 'protobuf==4.25.8' 'numpy==1.26.4' 'pillow==12.3.0' 'pycocotools==2.0.11'

"$PYTHON" - <<'PY'
import numpy as np
import torch
import torchvision
from pycocotools import mask
from coremltools.models.utils import load_spec

assert callable(load_spec)

assert torch.cuda.is_available(), "CUDA unavailable"
assert "A100" in torch.cuda.get_device_name(0), "Selected GPU is not an A100"
data = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(data).cuda().cpu().numpy(), data)
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 2 --limit 5 \
    --output-dir "$MODEL/result/.a100_smoke_$STAMP"
"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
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
assert scores["scope"]["completed_images"] == len(record["completed_image_ids"]) == 5000
assert scores["scope"]["categories"] == len(record["categories"]) == 80
assert record["dataset"] == "coco2017_val" and record["timing"]["warmup_iterations"] == 20
assert record["annotations_sha256"] == "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
summary = (
    f"apple/coreml-YOLOv3 | {torch.cuda.get_device_name(0)} | COCO2017 val2017\n"
    "Core ML graph executed by PyTorch/CUDA. FP32, 416x416 letterbox, batch 1, TF32 off.\n"
    "Confidence 0.001, NMS IoU 0.6, max 100 boxes, 20 warmups excluded.\n"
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
