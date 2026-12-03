#!/usr/bin/env bash
# The shenligong bucket is expected at /data. All inference runs on local CUDA.
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-/data/model inference for GPU adaptation}"
WORK="${COURTSIDE_WORK:-/workspace/courtside-a100-original}"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/davidsv-courtside-computer-vision-v1"
DATA_SRC="$BUCKET_ROOT/dataset/courtside-original-sources"
MODEL="$WORK/detection/ldx/models/davidsv-courtside-computer-vision-v1"
DATA="$WORK/dataset/courtside-original-sources"
SCORER="$SRC/result/original_sources_20261127T055352_006732Z/tennis-court-keypoints-v1_valid/evaluation_sources/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$WORK"
exec > >(tee "$WORK/a100_original_${STAMP}.log") 2>&1
echo 'CourtSide A100 launcher v3: reuse CUDA PyTorch; pin NumPy 1.26.4 and OpenCV 4.11.'

nvidia-smi
test -f "$SRC/weights/model.pt"
test -f "$SRC/inference_a100_original.py"
test -f "$DATA_SRC/tennis-court-keypoints-v1/annotations/instances_valid.json"
test -f "$SCORER"
mkdir -p "$MODEL/result" "$WORK/detection" "$DATA"
for item in inference weights sources; do
    cp -a "$SRC/$item" "$MODEL/"
done
cp "$SRC/inference_a100_original.py" "$MODEL/"
cp "$SCORER" "$WORK/detection/evaluate.py"
cp -a "$DATA_SRC/." "$DATA/"

python3 - "$DATA" "$MODEL" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,sys
data,model,scorer=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(scorer)=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
assert sha(model/'weights/model.pt')=='be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb'
ann=data/'tennis-court-keypoints-v1/annotations/instances_valid.json'
assert sha(ann)=='3a13fcb152d5b466e30f3bdc0a18405d17da1cf5dbab76350090564bf4dfbc97'
gt=json.loads(ann.read_text())
assert len(gt['images'])==60 and len(gt['annotations'])==474 and len(gt['categories'])==8
print('Verified original checkpoint, unchanged scorer and the same 60-image validation GT.')
PY

if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
    if [ "$(id -u)" = 0 ]; then
        apt-get update
        apt-get install -y python3-venv
    else
        echo 'python3-venv is required; install it before running this script.' >&2
        exit 1
    fi
fi
VENV="$WORK/.venv"
if ! test -x "$VENV/bin/python"; then
    python3 -m venv --system-site-packages "$VENV"
fi
PYTHON="$VENV/bin/python"
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export DETECTION_ENV_READY="$MODEL"
"$PYTHON" - "$WORK/framework_constraints.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
# Read package metadata before importing extensions against the old NumPy.
constraints=''.join(f'{name}=={version(name)}\n' for name in ['torch','torchvision'])
constraints += 'numpy==1.26.4\nopencv-python==4.11.0.86\npycocotools==2.0.11\n'
Path(sys.argv[1]).write_text(constraints)
print('Pinned runtime packages:',constraints.strip().replace('\n','; '))
PY
# Preserve the NVIDIA framework and use NumPy 1.x compatible image/scoring wheels.
"$PYTHON" -m pip install -c "$WORK/framework_constraints.txt" \
    'numpy==1.26.4' 'opencv-python==4.11.0.86' \
    'ultralytics==8.3.228' 'pycocotools==2.0.11'
if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    if [ "$(id -u)" = 0 ]; then
        apt-get update
        apt-get install -y libgl1 libglib2.0-0
    fi
    "$PYTHON" -c 'import cv2'
fi
"$PYTHON" - "$WORK/framework_constraints.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import torch,torchvision,ultralytics
for line in Path(sys.argv[1]).read_text().splitlines():
    name,expected=line.split('==',1)
    assert version(name)==expected, 'Framework version changed during dependency installation'
assert torch.cuda.is_available()
assert 'A100' in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops() and ultralytics.__version__=='8.3.228'
assert hasattr(torch.serialization,'get_unsafe_globals_in_checkpoint')
import numpy as np
import cv2
from pycocotools import mask as mask_utils
assert np.__version__=='1.26.4' and cv2.__version__=='4.11.0'
array=np.arange(12,dtype=np.float32).reshape(3,4)
tensor=torch.from_numpy(array)
np.testing.assert_array_equal(tensor.numpy(),array)
np.testing.assert_array_equal(tensor.to('cuda:0').cpu().numpy(),array)
boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]])
scores=torch.tensor([.9,.8])
assert torchvision.ops.nms(boxes,scores,.5).tolist()==[0]
mask=np.asfortranarray(np.array([[0,1],[1,0]],dtype=np.uint8))
np.testing.assert_array_equal(mask_utils.decode(mask_utils.encode(mask)),mask)
print('NUMPY_TORCH_CUDA_NMS_COCO_PREFLIGHT_PASSED')
print('GPU:',torch.cuda.get_device_name(0),'torch:',torch.__version__,
      'torchvision:',torchvision.__version__,'CUDA:',torch.version.cuda)
PY

"$PYTHON" -u "$MODEL/inference_a100_original.py" --device cuda:0 \
    --dataset-root "$DATA" --splits valid
"$PYTHON" - "$MODEL" <<'PY'
from pathlib import Path
import csv,hashlib,json,math,os,subprocess,sys
import torch,torchvision,ultralytics
root=Path(sys.argv[1])
state=json.loads((root/'result/latest_a100_original_run.json').read_text())
assert state['state']=='completed' and len(state['runs'])==1
run=Path(state['runs'][0]['run_dir'])
r=json.loads((run/'run.json').read_text())
m=json.loads((run/'standardized_detection/metrics.json').read_text())
gt=json.loads((run/'standardized_detection/annotations.json').read_text())
assert r['device']=='cuda:0' and r['scope']=='full'
assert r['dataset']=='tennis-court-keypoints-v1_valid'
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
Run: {run}
'''
(run/'summary.txt').write_text(summary)
(root/'result/latest_a100_run.txt').write_text(str(run)+'\n')
print(summary)
PY
echo "A100_ORIGINAL_VALID_COMPLETED $MODEL/result/latest_a100_run.txt"
