#!/usr/bin/env bash
set -euo pipefail
BUCKET_ROOT="${BUCKET_ROOT:-/data/model inference for GPU adaptation}"
WORK="${VISDRONE_WORK:-/workspace/visdrone-a100-original}"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/dronefreak-visdrone-yolov8s"
DATA_SRC="$BUCKET_ROOT/dataset/visdrone2019-det-val-dronefreak"
MODEL="$WORK/detection/ldx/models/dronefreak-visdrone-yolov8s"
DATA="$WORK/dataset/visdrone2019-det-val-dronefreak"
SCORER="$SRC/result/original_visdrone_20261127T074011_214309Z/visdrone2019-det-val-dronefreak_val/evaluation_sources/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$WORK" "$MODEL/result" "$WORK/detection" "$DATA"
exec > >(tee "$WORK/a100_${STAMP}.log") 2>&1
nvidia-smi
test -f "$SCORER"
test -f "$SRC/inference_a100_original.py"
test -f "$DATA_SRC/dataset_manifest.json"
for item in inference weights sources; do
    cp -R --no-preserve=all "$SRC/$item" "$MODEL/"
done
cp "$SRC/inference_a100_original.py" "$MODEL/"
cp "$SCORER" "$WORK/detection/evaluate.py"
cp -R --no-preserve=all "$DATA_SRC/." "$DATA/"

python3 - "$MODEL" "$DATA" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,sys
model,data,scorer=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(model/'weights/best.pt')=='29dae68ac5028cedac1f396333ac89cd9c74232691155243d70d9a1c16cdb24e'
assert sha(scorer)=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
manifest=json.loads((data/'dataset_manifest.json').read_text())
assert manifest['name']=='VisDrone2019-DET' and manifest['split']=='val' and not manifest['fallback_coco2017']
spec=manifest['splits']['val'];ann=data/spec['annotations']
assert sha(ann)==spec['annotations_sha256']
gt=json.loads(ann.read_text())
assert len(gt['images'])==548 and len(gt['annotations'])==38759 and len(gt['categories'])==11
assert {a['category_id'] for a in gt['annotations']}==set(range(1,11))
print('Verified original checkpoint, scorer, VisDrone2019-DET val: 548 images, 38759 GT.')
PY

if ! python3 -c 'import venv,ensurepip' >/dev/null 2>&1; then
    apt-get update
    apt-get install -y python3-venv
fi
VENV="$WORK/.venv-cu118"
if ! test -x "$VENV/bin/python"; then
    python3 -m venv "$VENV"
fi
PYTHON="$VENV/bin/python"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true DETECTION_ENV_READY="$MODEL"
pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip "$@"
}
pip_install install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0' 'torchvision==0.21.0'
printf '%s\n' 'torch==2.6.0' 'torchvision==0.21.0' 'numpy==1.26.4' \
    'opencv-python==4.11.0.86' 'ultralytics==8.4.155' 'pycocotools==2.0.11' > "$WORK/a100_constraints.txt"
pip_install install --index-url https://pypi.org/simple -c "$WORK/a100_constraints.txt" \
    'numpy==1.26.4' 'opencv-python==4.11.0.86' 'ultralytics==8.4.155' 'pycocotools==2.0.11'
if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    apt-get update
    apt-get install -y libgl1 libglib2.0-0
    "$PYTHON" -c 'import cv2'
fi
"$PYTHON" - <<'PY'
import numpy as np
import torch,torchvision,ultralytics,cv2
from pycocotools import mask as masks
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
assert torch.__version__=='2.6.0+cu118' and torchvision.__version__=='0.21.0+cu118'
assert np.__version__=='1.26.4' and ultralytics.__version__=='8.4.155' and cv2.__version__=='4.11.0'
assert torchvision.extension._has_ops()
a=np.arange(12,dtype=np.float32).reshape(3,4)
np.testing.assert_array_equal(torch.from_numpy(a).cuda().cpu().numpy(),a)
assert torchvision.ops.nms(torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]]),torch.tensor([.9,.8]),.5).tolist()==[0]
m=np.asfortranarray(np.array([[0,1],[1,0]],dtype=np.uint8))
np.testing.assert_array_equal(masks.decode(masks.encode(m)),m)
print('A100_NUMPY_TORCH_NMS_COCO_PREFLIGHT_PASSED',torch.cuda.get_device_name(0))
PY
"$PYTHON" -u "$MODEL/inference_a100_original.py" --device cuda:0 --dataset-root "$DATA" --splits val
"$PYTHON" -u "$MODEL/sources/report_a100_original_val.py"
