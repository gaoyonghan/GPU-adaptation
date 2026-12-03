#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${DFINE_SMALL_WORK:-/workspace/dfine-small-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
mkdir -p "$WORK" "$COCO"
WORK="$(cd -- "$WORK" && pwd -P)"
COCO="$(cd -- "$COCO" && pwd -P)"
SLUG=ustc-community-dfine-small-coco
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$WORK/detection/ldx/models/$SLUG"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
RUN="$MODEL/result/a100_coco2017_val_$STAMP"
mkdir -p "$MODEL/inference" "$MODEL/weights" "$MODEL/result"
exec > >(tee "$WORK/a100_$STAMP.log") 2>&1
nvidia-smi -L

cp "$SRC/inference.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{model.safetensors,config.json,preprocessor_config.json,source_manifest.json} "$MODEL/weights/"
cp "$BUCKET_ROOT/detection/evaluate.py" "$SCORER"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$SCORER" "$COCO" "$BUCKET_ROOT/dataset/COCO2017" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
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

verify(model / "weights/model.safetensors", "a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f")
verify(scorer, "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10")
archives = coco / "archives"
archives.mkdir(exist_ok=True)

def stage_archive(name, sha256):
    for candidate in (archives / name, coco / name):
        if candidate.is_file() and digest(candidate) == sha256:
            return candidate
    target = archives / name
    partial = target.with_suffix(".zip.partial")
    print(f"Copying {name} from the mounted bucket", flush=True)
    shutil.copyfile(mounted_dataset / name, partial)
    verify(partial, sha256)
    partial.replace(target)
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

export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 DETECTION_ENV_READY="$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

ready_for_dfine() {
    [[ -x "$1" ]] || return 1
    "$1" - <<'PY'
import numpy as np
import torch
import torchvision
import transformers
from pycocotools import mask
from transformers import DFineForObjectDetection, RTDetrImageProcessor

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops()
assert transformers.__version__ == "5.9.0" and np.__version__ == "1.26.4"
assert torch.from_numpy(np.zeros(1, dtype=np.float32)).numel() == 1
PY
}

PYTHON=""
for candidate in "${DFINE_SMALL_PYTHON:-}" "$WORK/.venv-cu118/bin/python" \
    "${RFDETR_LARGE_A100_WORK:-/workspace/rf-detr-large-a100}/.venv-cu118/bin/python" \
    "${DFINE_XL_WORK:-/workspace/dfine-xlarge-a100}/.venv/bin/python"; do
    if ready_for_dfine "$candidate"; then
        PYTHON="$candidate"
        echo "Reusing the installed A100 Transformers 5.9.0 environment: $PYTHON"
        break
    fi
done

if [[ -z "$PYTHON" ]]; then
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

    pip_install() {
        env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
            PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install --only-binary=:all: "$@"
    }
    pip_install --index-url https://pypi.org/simple 'pip==25.3' 'typing-extensions==4.15.0'
    pip_install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu118 \
        'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118'
    printf '%s\n' 'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118' > "$WORK/framework_constraints.txt"
    pip_install --index-url https://pypi.org/simple -c "$WORK/framework_constraints.txt" \
        'transformers==5.9.0' 'numpy==1.26.4' 'pycocotools==2.0.11' \
        'huggingface-hub==1.33.0' 'tokenizers==0.22.2' 'safetensors==0.8.0' 'pillow==12.3.0' 'scipy==1.15.3'
fi

"$PYTHON" - <<'PY'
import numpy as np
import torch
import torchvision
from pycocotools import mask
from transformers import DFineForObjectDetection, RTDetrImageProcessor

assert torch.cuda.is_available(), "CUDA unavailable"
assert "A100" in torch.cuda.get_device_name(0), "Selected GPU is not an A100"
assert torchvision.extension._has_ops(), "TorchVision operators unavailable"
data = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(data).cuda().cpu().numpy(), data)
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$SCORER" --run-dir "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - "$RUN" <<'PY'
from pathlib import Path
import json
import sys
import torch
import torchvision
import transformers

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_text())
scores = json.loads((run / "standardized_detection/metrics.json").read_text())
assert record["device"] == "cuda:0" and record["scope"] == "full"
assert scores["scope"]["completed_images"] == record["timing"]["actual_timed_images"] == 5000
assert scores["scope"]["categories"] == len(record["categories"]) == 80
environment = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   torchvision=torchvision.__version__, transformers=transformers.__version__,
                   cuda=torch.version.cuda, python=sys.executable)
(run / "a100_environment.json").write_text(json.dumps(environment, indent=2) + "\n")
summary = (
    f"ustc-community/dfine-small-coco | {torch.cuda.get_device_name(0)} | COCO2017 val2017\n"
    "FP32, 640x640, batch 1, TF32 disabled, 20 warmups excluded\n"
    f"AP: {scores['metrics']['AP']:.6%}\n"
    f"AP50: {scores['metrics']['AP50']:.6%}\n"
    f"Mean synchronized forward: {record['timing']['average_forward_ms_per_image']:.6f} ms/image\n"
    f"Run directory: {run}\n"
)
(run / "summary.txt").write_text(summary)
(run.parent / "latest_a100_run.txt").write_text(str(run) + "\n")
print(summary, end="")
PY
