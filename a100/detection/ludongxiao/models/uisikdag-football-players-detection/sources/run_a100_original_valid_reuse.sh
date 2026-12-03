#!/usr/bin/env bash
# The shenligong bucket is expected at /data. All inference runs on local CUDA.
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${FOOTBALL_WORK:-/workspace/football-a100-original}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/uisikdag-football-players-detection"
DATA_SRC="$BUCKET_ROOT/dataset/roboflow-football-players-detection-v1"
MODEL="$WORK/detection/ldx/models/uisikdag-football-players-detection"
DATA="$WORK/dataset/roboflow-football-players-detection-v1"
SCORER="$SRC/result/original_football_20261127T063043_684184Z/roboflow-football-players-detection-v1_valid/evaluation_sources/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
exec > >(tee "$WORK/a100_original_${STAMP}.log") 2>&1
echo 'Football A100: isolated Python3.10, original Ultralytics8.0.25, pinned NumPy/OpenCV.'

nvidia-smi
test -f "$SRC/weights/best.pt"
test -f "$SRC/inference_a100_original.py"
test -f "$DATA_SRC/annotations/instances_valid.json"
test -f "$SCORER"
mkdir -p "$MODEL/"{inference,weights,sources,result} "$WORK/detection" "$DATA/annotations"
cp "$SRC/inference/"{adapter,coco_output,original_adapter,runner}.py "$MODEL/inference/"
cp "$SRC/weights/"{best.pt,config.json,source_manifest.json} "$MODEL/weights/"
cp "$SRC/sources/prepare_original_dataset.py" "$MODEL/sources/"
cp "$SRC/inference_a100_original.py" "$MODEL/"
cp "$SCORER" "$WORK/detection/evaluate.py"
cp "$DATA_SRC/"{archive.zip,dataset_manifest.json,roboflow_version.json} "$DATA/"
cp "$DATA_SRC/annotations/instances_valid.json" "$DATA/annotations/"

unset PYTHONPATH PYTHONHOME
python3 - "$DATA" "$MODEL" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,sys
from zipfile import ZipFile
data,model,scorer=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(scorer)=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
assert sha(model/'weights/best.pt')=='844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730'
manifest_path=data/'dataset_manifest.json'
assert sha(manifest_path)=='49219b735848c11a4816e2d1d2dd0cf3cabb93b4a51024684d348e0fbc8856b1'
manifest=json.loads(manifest_path.read_text())
archive=data/'archive.zip'
assert sha(archive)=='66c54887b733e62020c3ee484998fae2eb084f64a447071f69181a68db86c60b'
with ZipFile(archive) as source:
    for entry in manifest['files']:
        relative=Path(entry['path'])
        if not relative.is_relative_to('source'):
            continue
        target=(data/relative).resolve()
        assert target.is_relative_to(data/'source')
        content=source.read(relative.relative_to('source').as_posix())
        assert hashlib.sha256(content).hexdigest()==entry['sha256'],relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
ann=data/'annotations/instances_valid.json'
assert sha(ann)=='d3c17744b5643a09b3a5961ca7aa38960d734197e250c36cb639fe9a5b48c1d6'
gt=json.loads(ann.read_text())
assert len(gt['images'])==38 and len(gt['annotations'])==905 and len(gt['categories'])==4
print('Verified original checkpoint, unchanged scorer and the same 38-image validation GT.')
PY

export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export DETECTION_ENV_READY="$MODEL"
export UV_PYTHON_INSTALL_DIR="$WORK/.python"
export UV_PYTHON_BIN_DIR="$WORK/.python-bin"
export UV_CACHE_DIR="$WORK/.uv-cache"

cat > "$WORK/framework_constraints.txt" <<'CONSTRAINTS'
torch==2.6.0+cu118
torchvision==0.21.0+cu118
numpy==1.26.4
opencv-python==4.11.0.86
pycocotools==2.0.11
ultralytics==8.0.25
setuptools<81
CONSTRAINTS

# Keep pip configuration local to the selected Python environment.
pip_local() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL PIP_CONFIG_FILE=/dev/null \
        "$PYTHON" -m pip "$@"
}

install_football_environment() {
    if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
        if [ "$(id -u)" = 0 ]; then
            apt-get update
            apt-get install -y python3-venv
        else
            echo 'python3-venv is required; install it before running this script.' >&2
            exit 1
        fi
    fi
    VENV="$WORK/.venv-py310"
    if ! test -x "$VENV/bin/python"; then
        if command -v python3.10 >/dev/null 2>&1 && python3.10 -c 'import venv, ensurepip' >/dev/null 2>&1; then
            python3.10 -m venv "$VENV"
        else
            BOOT="$WORK/.bootstrap"
            if ! test -x "$BOOT/bin/python"; then
                python3 -m venv "$BOOT"
            fi
            env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL PIP_CONFIG_FILE=/dev/null \
                "$BOOT/bin/python" -m pip install --index-url https://pypi.org/simple 'uv==0.9.5'
            "$BOOT/bin/uv" --no-config venv --managed-python --python 3.10 --seed "$VENV"
        fi
    fi
    PYTHON="$VENV/bin/python"
    "$PYTHON" -c 'import sys; assert sys.version_info[:2]==(3,10); print(sys.version)'
    pip_local install --only-binary=:all: --index-url https://pypi.org/simple 'pip==25.3'
    pip_local install --only-binary=:all: -c "$WORK/framework_constraints.txt" \
        --index-url https://pypi.org/simple 'typing-extensions==4.15.0'
    pip_local install --only-binary=:all: -c "$WORK/framework_constraints.txt" \
        'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' \
        --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu118
    pip_local install -c "$WORK/framework_constraints.txt" --index-url https://pypi.org/simple \
        'numpy==1.26.4' 'opencv-python==4.11.0.86' 'ultralytics==8.0.25' \
        'pycocotools==2.0.11' 'setuptools<81'
}

PLANE_PYTHON="${PLANE_WORK:-/workspace/plane-a100-original}/.venv-py310-cu118/bin/python"
if [[ -x "$PLANE_PYTHON" ]] && "$PLANE_PYTHON" - "$WORK/framework_constraints.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import torch
import torchvision

assert sys.version_info[:2] == (3, 10)
for line in Path(sys.argv[1]).read_text().splitlines():
    if "==" in line:
        name, expected = line.split("==", 1)
        if name != "ultralytics":
            assert version(name) == expected, name
assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops()
PY
then
    PYTHON="$PLANE_PYTHON"
    OVERLAY="$WORK/.ultralytics-8.0.25"
    WHEEL=ultralytics-8.0.25-py3-none-any.whl
    echo "Reusing Plane Detector CUDA packages; staging the football Ultralytics wheel."
    cp "$SRC/sources/$WHEEL" "$WORK/$WHEEL"
    printf '%s  %s\n' '8858437f9ab30754aa8fd8ef272660e4d87cf9eca8d8aa485734c9ab2c3984a4' "$WORK/$WHEEL" | sha256sum -c -
    pip_local install --no-index --no-deps --upgrade --target "$OVERLAY" "$WORK/$WHEEL"
    export PYTHONPATH="$OVERLAY"
else
    install_football_environment
fi

if ! "$PYTHON" -c 'import cv2' >/dev/null 2>&1; then
    if [ "$(id -u)" = 0 ]; then
        apt-get update
        apt-get install -y libgl1 libglib2.0-0
    fi
    "$PYTHON" -c 'import cv2'
fi
"$PYTHON" - "$WORK/framework_constraints.txt" "$MODEL" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import torch,torchvision
from unittest.mock import patch
model=Path(sys.argv[2])
private_home=model/'result/.cache/runtime_home'
config=private_home/'.config/Ultralytics'
config.mkdir(parents=True,exist_ok=True)
import json
(config/'settings.yaml').write_text(json.dumps(dict(
    datasets_dir=str(model.parents[3]/'dataset'),weights_dir=str(model/'weights'),
    runs_dir=str(model/'result'),sync=False,uuid=0,settings_version='0.0.1')))
with patch.object(Path,'home',return_value=private_home):
    import ultralytics
for line in Path(sys.argv[1]).read_text().splitlines():
    if '==' not in line:continue
    name,expected=line.split('==',1)
    assert version(name)==expected, 'Framework version changed during dependency installation'
assert torch.cuda.is_available()
assert 'A100' in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops() and ultralytics.__version__=='8.0.25'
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
import torch,torchvision
from importlib.metadata import version
root=Path(sys.argv[1])
state=json.loads((root/'result/latest_a100_original_run.json').read_text())
assert state['state']=='completed' and len(state['runs'])==1
run=Path(state['runs'][0]['run_dir'])
r=json.loads((run/'run.json').read_text())
m=json.loads((run/'standardized_detection/metrics.json').read_text())
gt=json.loads((run/'standardized_detection/annotations.json').read_text())
assert r['device']=='cuda:0' and r['scope']=='full'
assert r['dataset']=='roboflow-football-players-detection-v1_valid'
assert len(r['completed_image_ids'])==38 and len(gt['annotations'])==905
assert [c['id'] for c in r['categories']]==list(range(1,5))
rows=list(csv.DictReader((run/'forward_timings.csv').open()))
assert [int(row['image_id']) for row in rows]==r['completed_image_ids']
seconds=[float(row['forward_seconds']) for row in rows]
assert all(math.isfinite(x) and x>0 for x in seconds)
total=math.fsum(seconds)
assert total==r['timing']['total_forward_seconds']
ms=1000*total/38
assert ms==r['timing']['average_forward_ms_per_image']
assert json.loads((run/'runtime_validation.json').read_text())['status']=='passed'
assert hashlib.sha256((run/'predictions.json').read_bytes()).hexdigest()==r['predictions_sha256']
env=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,torchvision=torchvision.__version__,
         ultralytics=version('ultralytics'),cuda=torch.version.cuda,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
         dtype='float32',batch_size=1,input_size=[800,800],tf32=False)
(run/'a100_environment.json').write_text(json.dumps(env,indent=2)+'\n')
with (run/'a100_requirements.txt').open('w') as f:
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
summary=f'''uisikdag/yolo-v8-football-players-detection | A100
Dataset: football-players-detection v1 / valid; 38 images, 905 GT, 4 original classes.
Original four-class model; FP32, batch1, 800x800, TF32 disabled; 20 warmups excluded.
AP: {m['metrics']['AP']*100:.6f}%
AP50: {m['metrics']['AP50']*100:.6f}%
Mean synchronized pure forward: {ms:.6f} ms/image
S5000 reference: AP 53.626302%, AP50 76.398400%, forward 9.691245 ms/image.
Run: {run}
'''
(run/'summary.txt').write_text(summary)
(root/'result/latest_a100_run.txt').write_text(str(run)+'\n')
print(summary)
PY
echo "A100_ORIGINAL_VALID_COMPLETED $MODEL/result/latest_a100_run.txt"
