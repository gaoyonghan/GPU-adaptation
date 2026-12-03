#!/usr/bin/env bash
# Run from the A100 CCI container after the shenligong bucket is mounted at /data.
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-/data/model inference for GPU adaptation}"
WORK="${COURTSIDE_WORK:-/workspace/courtside-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/davidsv-courtside-computer-vision-v1"
MODEL="$WORK/detection/ldx/models/davidsv-courtside-computer-vision-v1"
EVALUATOR_SOURCE="$SRC/result/coco2017_val_20261125T020602_601602Z/evaluation_sources/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$WORK"
exec > >(tee "$WORK/a100_${STAMP}.log") 2>&1
echo "Starting CourtSide on A100; work directory: $WORK"
nvidia-smi
test -f "$SRC/weights/model.pt"
test -f "$EVALUATOR_SOURCE"
if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1 || ! command -v unzip >/dev/null; then
    apt-get update
    apt-get install -y python3-venv unzip
fi
mkdir -p "$MODEL/result" "$WORK/detection" "$COCO/annotations"
for item in inference.py inference weights sources; do
    cp -a "$SRC/$item" "$MODEL/"
done
cp "$EVALUATOR_SOURCE" "$WORK/detection/evaluate.py"

if ! test -d "$COCO/val2017"; then
    echo 'Copying COCO val2017 archive from the bucket to local disk...'
    cp "$BUCKET_ROOT/dataset/COCO2017/val2017.zip" "$COCO/val2017.zip"
    unzip -q -o "$COCO/val2017.zip" -d "$COCO"
fi
if ! test -f "$COCO/annotations/instances_val2017.json"; then
    echo 'Copying original COCO annotations archive...'
    cp "$BUCKET_ROOT/dataset/COCO2017/annotations_trainval2017.zip" "$COCO/annotations_trainval2017.zip"
    unzip -q -o "$COCO/annotations_trainval2017.zip" 'annotations/instances_val2017.json' -d "$COCO"
fi
python3 - "$COCO" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,sys
coco=Path(sys.argv[1]); annotation=coco/'annotations/instances_val2017.json'
assert hashlib.sha256(annotation.read_bytes()).hexdigest()=='e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f', 'Original COCO annotation hash differs'
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10', 'Shared evaluator hash differs'
data=json.loads(annotation.read_text());assert len(data['images'])==5000
missing=[r['file_name'] for r in data['images'] if not (coco/'val2017'/r['file_name']).is_file()]
assert not missing, f'COCO images missing: {missing[:10]}'
print('Original annotation, all 5000 image paths and unchanged evaluator verified.')
PY

VENV="$WORK/.venv"
if ! test -x "$VENV/bin/python"; then
    python3 -m venv --system-site-packages "$VENV"
fi
PYTHON="$VENV/bin/python"
"$PYTHON" -m pip install --upgrade pip
# Reuse the CUDA image's matching PyTorch/TorchVision when it meets the adapter's
# requirements; otherwise install the official CUDA11.8 pair into this venv.
if ! "$PYTHON" - <<'PY'
import torch,torchvision
assert torch.cuda.is_available(), 'CUDA PyTorch unavailable'
assert hasattr(torch.serialization,'get_unsafe_globals_in_checkpoint'), 'PyTorch>=2.6 required'
assert torchvision.extension._has_ops(), 'Native TorchVision NMS required'
PY
then
    "$PYTHON" -m pip install 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' \
        --index-url https://download.pytorch.org/whl/cu118
fi
"$PYTHON" -m pip install 'ultralytics==8.3.228' 'numpy<2' 'opencv-python==4.11.0.86' pycocotools
if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    apt-get update
    apt-get install -y libgl1 libglib2.0-0
    "$PYTHON" -c 'import cv2'
fi

export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export DETECTION_ENV_READY="$MODEL"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
RUN="$MODEL/result/a100_coco2017_val_$STAMP"
export COURTSIDE_A100_RUN="$RUN"
"$PYTHON" - <<'PY'
import torch,torchvision,ultralytics
assert torch.cuda.is_available(), 'CUDA unavailable; check NVIDIA driver and CUDA image'
assert 'A100' in torch.cuda.get_device_name(0), 'Selected GPU is not an A100'
assert ultralytics.__version__=='8.3.228'
print('GPU:',torch.cuda.get_device_name(0),'torch:',torch.__version__,'torchvision:',torchvision.__version__,'CUDA:',torch.version.cuda)
PY
"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$WORK/detection/evaluate.py" --run-dir "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - <<'PY'
from pathlib import Path
import csv,hashlib,json,math,os,torch,torchvision,ultralytics
run=Path(os.environ['COURTSIDE_A100_RUN'])
r=json.loads((run/'run.json').read_text()); m=json.loads((run/'standardized_detection/metrics.json').read_text())
assert r['device']=='cuda:0' and r['scope']=='full' and len(r['completed_image_ids'])==5000
assert [c['id'] for c in r['categories']]==[37,43]
with (run/'forward_timings.csv').open() as stream:seconds=[float(row['forward_seconds']) for row in csv.DictReader(stream)]
assert len(seconds)==5000 and all(math.isfinite(s) and s>0 for s in seconds)
ms=1000*math.fsum(seconds)/5000
assert math.isclose(ms,r['timing']['average_forward_ms_per_image'],rel_tol=0,abs_tol=1e-12)
env=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,torchvision=torchvision.__version__,
    ultralytics=ultralytics.__version__,cuda=torch.version.cuda,selected_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
    inference_sha256=hashlib.sha256((run.parents[1]/'inference.py').read_bytes()).hexdigest())
(run/'a100_environment.json').write_text(json.dumps(env,indent=2)+'\n')
summary=f'''Davidsv/CourtSide-Computer-Vision-v1 | A100
COCO2017 val2017: 5000 images, sports ball37 / tennis racket43 two-class cross-domain evaluation.
Original ten-class checkpoint; FP32, batch1, 640x640, TF32 disabled; 20 warmups excluded.
AP: {m['metrics']['AP']:.6%}
AP50: {m['metrics']['AP50']:.6%}
Mean synchronized pure forward: {ms:.6f} ms/image
Run: {run}
'''
(run/'summary.txt').write_text(summary)
print(summary)
(run.parent/'latest_a100_run.txt').write_text(str(run)+'\n')
PY
echo "A100_RUN_COMPLETED $RUN"
