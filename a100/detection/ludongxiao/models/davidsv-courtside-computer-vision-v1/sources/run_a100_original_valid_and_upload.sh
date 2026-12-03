#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${COURTSIDE_WORK:-/workspace/courtside-a100-original}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SLUG=davidsv-courtside-computer-vision-v1
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
DATA_SRC="$BUCKET_ROOT/dataset/courtside-original-sources"
MODEL="$WORK/detection/ldx/models/$SLUG"
DATA="$WORK/dataset/courtside-original-sources"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"
BUCKET_RUN="$SRC/result/a100_tennis_court_keypoints_v1_valid_$STAMP"
mkdir -p "$MODEL"/{inference,weights,sources,result} "$DATA"
exec > >(tee "$WORK/a100_original_$STAMP.log") 2>&1
nvidia-smi -L
cp "$SRC/inference_a100_original.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,original_adapter,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{model.pt,config.txt,source_manifest.json,requirements.txt} "$MODEL/weights/"
cp "$SRC/sources/"{prepare_original_datasets.py,checkpoint_inspection.json} "$MODEL/sources/"
cp "$BUCKET_ROOT/detection/evaluate.py" "$SCORER"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$SCORER" "$DATA" "$DATA_SRC" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

model, scorer, dataset, mounted = map(Path, sys.argv[1:])
assets = {
    "inference_a100_original.py": "24e5c66046fd6c2e6cf389d7b70d8f4903ee61037bccaaf648480be995dba590",
    "inference/adapter.py": "d59f0b42a4d92f1649854bf2a1daa03e0dd2370b4e302659f2ffb0ff217b52b5",
    "inference/coco_output.py": "8ac6413e4e5c028f5c2392f761818c2c809d43dcdcf8cdce823b313101f79c10",
    "inference/original_adapter.py": "7f4ae83822cffa02f9a28f41d4531be6c5279d743c06e207b3544d404353561a",
    "inference/runner.py": "0c247aa2a52db821ef1dc54284539af24d125b89b75f5fa24bf7714fb1912b08",
    "sources/prepare_original_datasets.py": "5d76c53ddd7bdc1531bdf59c6d4f968ce8f83098be81b85318d2950645c74cc0",
    "sources/checkpoint_inspection.json": "4f7a714b8d63c2a31bf87ecf3e71f03e3a9b83516d57bb9cc4c2c1751fefbaff",
    "weights/requirements.txt": "e9c61f3cd000a5761d3eb04d0c2d0224df4cbb66efb56548a168155bafd06172",
    "weights/model.pt": "be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb",
    "weights/config.txt": "2329b0ecb23501df4ebcb512cbd304c841b54fd3414141e839eece43d558e4b5",
    "weights/source_manifest.json": "f6af55dd62dc0b234ade8b97d5c3407bb988d6a4547175dce03c4fb0420ee324",
}
for name, expected in assets.items():
    assert hashlib.sha256((model / name).read_bytes()).hexdigest() == expected, name
assert hashlib.sha256(scorer.read_bytes()).hexdigest() == "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"

def stage(relative, expected):
    assert not relative.is_absolute() and ".." not in relative.parts
    target = dataset / relative
    content = (mounted / relative).read_bytes()
    assert hashlib.sha256(content).hexdigest() == expected, relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target

index = json.loads(stage(Path("dataset_manifest.json"),
                         "ff13eee36a8f1c2e291ca9de8e97e18fa87dabb8e7222fbb97859653b1f14da3").read_bytes())
assert len(index["datasets"]) == 1
item = index["datasets"][0]
folder = Path(item["id"])
assert folder == Path("tennis-court-keypoints-v1")
manifest = json.loads(stage(Path(item["manifest"]), item["manifest_sha256"]).read_bytes())
for entry in manifest["files"]:
    stage(folder / entry["path"], entry["sha256"])

valid = manifest["splits"]["valid"]
ann = stage(folder / valid["annotations"], "3a13fcb152d5b466e30f3bdc0a18405d17da1cf5dbab76350090564bf4dfbc97")
gt = json.loads(ann.read_bytes())
assert (len(gt["images"]), len(gt["annotations"]), len(gt["categories"])) == (60, 474, 8)
assert [p["id"] for p in gt["categories"]] == list(range(3, 11))
image_digest = hashlib.sha256()
for name in sorted(p["file_name"] for p in gt["images"]):
    assert name == Path(name).name
    content = (dataset / folder / valid["images_dir"] / name).read_bytes()
    image_digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
assert image_digest.hexdigest() == "0c1242374bd21b5f7ef8718db82fabee9d86dac4612bbc8ad8d5c59eda0e579b"
print("TennisCV tennis-court-keypoints v1 / valid verified: 60 images, 474 boxes, 8 categories.", flush=True)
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
    'ultralytics==8.3.228' 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pycocotools==2.0.11'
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
assert ultralytics.__version__ == "8.3.228" and torchvision.extension._has_ops()
values = np.arange(4, dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(values).cuda().cpu().numpy(), values)
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
assert torchvision.ops.nms(boxes, torch.tensor([.9, .8]), .5).tolist() == [0]
binary = np.asfortranarray([[1, 0], [0, 1]], dtype=np.uint8)
np.testing.assert_array_equal(mask.decode(mask.encode(binary)), binary)
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)
PY

"$PYTHON" -u "$MODEL/inference_a100_original.py" --device cuda:0 --dataset-root "$DATA" --splits valid
"$PYTHON" - "$MODEL" "$BUCKET_RUN" <<'PY'
from pathlib import Path
import csv,hashlib,json,math,os,subprocess,sys
import torch,torchvision,ultralytics
root,bucket_run=map(Path,sys.argv[1:])
state=json.loads((root/'result/latest_a100_original_run.json').read_text())
assert state['state']=='completed' and len(state['runs'])==1
run=Path(state['runs'][0]['run_dir']).resolve(strict=True)
assert run.is_relative_to(root/'result') and run.name=='tennis-court-keypoints-v1_valid'
r=json.loads((run/'run.json').read_text())
m=json.loads((run/'standardized_detection/metrics.json').read_text())
gt=json.loads((run/'standardized_detection/annotations.json').read_text())
assert r['device']=='cuda:0' and r['scope']=='full'
assert r['dataset']=='tennis-court-keypoints-v1_valid'
assert r['annotations_sha256']=='3a13fcb152d5b466e30f3bdc0a18405d17da1cf5dbab76350090564bf4dfbc97'
assert m['scope']['completed_images']==60
assert len(r['completed_image_ids'])==60 and len(gt['annotations'])==474
assert [c['id'] for c in r['categories']]==list(range(3,11))
rows=list(csv.DictReader((run/'forward_timings.csv').open()))
assert [int(row['image_id']) for row in rows]==r['completed_image_ids']
seconds=[float(row['forward_seconds']) for row in rows]
assert all(math.isfinite(x) and x>0 for x in seconds)
total=math.fsum(seconds)
assert total==r['timing']['total_forward_seconds']
ms=1000*total/60
assert ms==r['timing']['average_forward_ms_per_image']
assert json.loads((run/'runtime_validation.json').read_text())['status']=='passed'
assert hashlib.sha256((run/'predictions.json').read_bytes()).hexdigest()==r['predictions_sha256']
env=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,torchvision=torchvision.__version__,
         ultralytics=ultralytics.__version__,cuda=torch.version.cuda,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
         dtype='float32',batch_size=1,input_size=[640,640],tf32=False)
(run/'a100_environment.json').write_text(json.dumps(env,indent=2)+'\n')
with (run/'a100_requirements.txt').open('w') as f:
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
summary=f'''Davidsv/CourtSide-Computer-Vision-v1 | A100
Dataset: tennis-court-keypoints v1 / valid; 60 images, 474 GT, 8 court/net classes.
Original ten-class model; FP32, batch1, 640x640, TF32 disabled; 20 warmups excluded.
AP: {m['metrics']['AP']*100:.6f}%
AP50: {m['metrics']['AP50']*100:.6f}%
Mean synchronized pure forward: {ms:.6f} ms/image
S5000 reference: AP 99.484782%, AP50 99.597772%, forward 6.004996 ms/image.
Run directory: {run}
Bucket directory: {bucket_run}
'''
(run/'summary.txt').write_text(summary)

print(summary)
PY
RUN="$("$PYTHON" - "$MODEL/result/latest_a100_original_run.json" <<'PY'
import json
import sys
from pathlib import Path

record = json.loads(Path(sys.argv[1]).read_text())
print(record["runs"][0]["run_dir"])
PY
)"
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

target.mkdir(parents=True)
(target / "local_run_path.txt").write_text(str(source) + "\n")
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
(source.parent.parent / "latest_a100_run.txt").write_text(str(target) + "\n")
print(f"Saved and verified {len(files)} result files in {target}", flush=True)
PY
