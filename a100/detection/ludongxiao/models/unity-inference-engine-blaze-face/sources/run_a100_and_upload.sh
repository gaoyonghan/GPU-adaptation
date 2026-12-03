#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${BLAZEFACE_A100_WORK:-/workspace/unity-blazeface-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
mkdir -p "$WORK" "$COCO"
WORK="$(cd -- "$WORK" && pwd -P)"
COCO="$(cd -- "$COCO" && pwd -P)"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/unity-inference-engine-blaze-face"
HISTORY="$SRC/result/history/full_coco2017_val_s5000"
DATA="$WORK/data/coco2017_val"
RUN="$WORK/results/a100_coco2017_$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"

exec 9>"$WORK/.a100-run.lock"
flock -x 9
cd "$WORK"
mkdir -p model reference/s5000 "$DATA"
nvidia-smi -L
cp "$HISTORY/evaluation_sources/"{run_blazeface,blazeface_runtime}.py .
cp "$HISTORY/"{metrics,input_manifest}.json reference/s5000/
cp "$SRC/sources/report_a100.py" .
cp "$SRC/weights/"{blaze_face_short_range.onnx,anchors.csv} model/
cp "$BUCKET_ROOT/dataset/coco2017_faces.json" "$DATA/annotations.json"
sha256sum --strict -c <<'SHA'
33658b1d4891f27ee7a0afa7b1085c63fe5687fd03945ae7217f640a201e5a9a  run_blazeface.py
3180e8dfcb8d06ddfba24a092eef2ad530fca010528d6053ef3424588340286f  blazeface_runtime.py
a24fdeed9c839e91486359b17ac9ee77f364ae817a0997781248aa288574c9cb  reference/s5000/input_manifest.json
a2b5f7afa1b18174cdc1f861f3038bfe63426bfb2575d1709a91c9f72fa80723  reference/s5000/metrics.json
e42f5e15f6faeb68079315427b7f959a7521d8713f3d9324254e40c88c4ef37d  report_a100.py
587fa34c93de9a523e691669d2405671d67faad86e595e9a63c6d3db401f18f4  model/blaze_face_short_range.onnx
f56366c69183510e6bcee214d26793d9148cb6a5ab6a4199c8c8c61690e19a86  model/anchors.csv
868c19d4085ba6efed15a5e48e88c1b4b323b1f40db7cb0637f097be3c8ca925  data/coco2017_val/annotations.json
SHA

unset PYTHONPATH PYTHONHOME
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
python3 - "$COCO" "$BUCKET_ROOT/dataset/COCO2017/val2017.zip" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import shutil
import sys

coco, mounted = map(Path, sys.argv[1:])
gt = json.loads(Path("data/coco2017_val/annotations.json").read_text())
ref = json.loads(Path("reference/s5000/input_manifest.json").read_text())
assert (len(gt["images"]), len(gt["annotations"]), len(gt["categories"])) == (5000, 2011, 1)
assert [(im["id"], im["file_name"]) for im in sorted(gt["images"], key=lambda im: im["id"])] == [
    (im["image_id"], im["file_name"]) for im in ref["images"]
]
images = coco / "val2017"
images.mkdir(exist_ok=True)
missing = []
for im in ref["images"]:
    name = im["file_name"]
    assert Path(name).name == name and name.endswith(".jpg")
    dest = images / name
    if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != im["sha256"]:
        missing.append(im)
if missing:
    sha_archive = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"

    def digest(path):
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                sha.update(block)
        return sha.hexdigest()

    candidates = (coco / "archives/val2017.zip", coco / "val2017.zip")
    archive = next((p for p in candidates if p.is_file() and digest(p) == sha_archive), None)
    if archive is None:
        archive = candidates[0]
        archive.parent.mkdir(exist_ok=True)
        partial = archive.with_suffix(".zip.partial")
        shutil.copyfile(mounted, partial)
        assert digest(partial) == sha_archive
        partial.replace(archive)
    with ZipFile(archive) as source:
        for im in missing:
            name = im["file_name"]
            content = source.read("val2017/" + name)
            assert hashlib.sha256(content).hexdigest() == im["sha256"], name
            dest = images / name
            temporary = dest.with_suffix(".jpg.partial")
            temporary.write_bytes(content)
            temporary.replace(dest)
print("Verified the same 5000 COCO val2017 images and 2011 COCO-WholeBody face boxes.", flush=True)
PY

PYTHON="${BLAZEFACE_PYTHON:-${YOLOX_WORK:-/workspace/qualcomm-yolox-a100}/.venv-cu118/bin/python}"
if [[ -x "$PYTHON" ]] && "$PYTHON" - <<'PY'
from importlib.metadata import version

import torch

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
for name, expected in {
    "numpy": "1.26.4", "onnx": "1.18.0", "onnxruntime": "1.22.1",
    "Pillow": "12.3.0", "pycocotools": "2.0.11",
}.items():
    assert version(name) == expected, name
PY
then
    echo "Reusing the installed A100 CUDA/ONNX environment."
else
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
    pip_install() {
        env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
            PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install --only-binary=:all: "$@"
    }
    pip_install --index-url https://pypi.org/simple 'pip==25.3' 'typing-extensions==4.15.0'
    pip_install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0+cu118'
    pip_install --index-url https://pypi.org/simple \
        'numpy==1.26.4' 'onnx==1.18.0' 'onnxruntime==1.22.1' 'Pillow==12.3.0' 'pycocotools==2.0.11'
fi

"$PYTHON" - "$COCO/val2017" <<'PY'
from pathlib import Path
import json
import sys

import onnxruntime as ort
import torch
from blazeface_runtime import load_model
from run_blazeface import preprocess

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
torch.set_num_threads(8)
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
image = json.loads(Path("reference/s5000/input_manifest.json").read_text())["images"][0]
array, _ = preprocess(Path(sys.argv[1]) / image["file_name"])
model_path = Path("model/blaze_face_short_range.onnx")
model = load_model(model_path, torch.device("cuda:0"))
session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
reference = session.run(model.output_names, {model.input_name: array})
with torch.inference_mode():
    raw = model(torch.from_numpy(array).cuda())
    for name, expected in zip(model.output_names, reference):
        torch.testing.assert_close(raw[name].cpu(), torch.from_numpy(expected), atol=1e-3, rtol=1e-4)
print("A100 FP32 preflight passed against the original ONNX on one real image.", flush=True)
PY

"$PYTHON" -u run_blazeface.py --device cuda:0 --images-dir "$COCO/val2017" --output "$RUN"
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
assert source.name.startswith("a100_coco2017_")
metrics_file = source / "metrics.json"
metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
assert metrics["model"] == "unity/inference-engine-blaze-face"
assert metrics["timing"]["warmup_iterations"] == 20
assert metrics["timing"]["synchronize_before_and_after_forward"]
metrics["notes"][0] = metrics["notes"][0].replace("PyTorch/MUSA", "PyTorch/CUDA")
metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
