#!/usr/bin/env bash
set -euo pipefail
BUCKET_ROOT="${BUCKET_ROOT:-/data/model inference for GPU adaptation}"
WORK="${CIASIMBAYA_WORK:-/workspace/ciasimbaya-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/ciasimbaya-objectdetection"
MODEL="$WORK/detection/ldx/models/ciasimbaya-objectdetection"
SCORER="$SRC/result/coco2017_val_20261124T135230_988254Z/evaluation_sources/upstream/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$WORK" "$MODEL/result" "$WORK/detection" "$COCO"
exec > >(tee "$WORK/a100_${STAMP}.log") 2>&1
nvidia-smi
test -f "$SRC/weights/pytorch_model.bin"
test -f "$SCORER"
for item in inference.py inference weights sources; do
    cp -R --no-preserve=all "$SRC/$item" "$MODEL/"
done
cp "$SCORER" "$WORK/detection/evaluate.py"

python3 - "$COCO" "$BUCKET_ROOT/dataset/COCO2017" "$MODEL" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,shutil,sys,zipfile,zlib
coco,source,model,scorer=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
assert sha(model/'weights/pytorch_model.bin')=='7bd3d719aaea1dc63844e7ced0c820fa5e4cc7b041beea54f18559a88717f287'
assert sha(scorer)=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
archives=coco/'archives';archives.mkdir(exist_ok=True)
for name,digest in [
    ('val2017.zip','4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05'),
    ('annotations_trainval2017.zip','113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268')]:
    path=archives/name
    if not path.exists():
        print('Copying COCO archive:',name,flush=True)
        partial=archives/(name+'.partial')
        shutil.copyfile(source/name,partial)
        partial.replace(path)
    assert sha(path)==digest,'COCO archive SHA256 mismatch: '+name
with zipfile.ZipFile(archives/'annotations_trainval2017.zip') as z:
    dest=coco/'annotations/instances_val2017.json'
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with z.open('annotations/instances_val2017.json') as src,dest.open('wb') as out:
            shutil.copyfileobj(src,out)
assert sha(dest)=='e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
gt=json.loads(dest.read_text())
assert len(gt['images'])==5000 and len(gt['annotations'])==36781 and len(gt['categories'])==80
with zipfile.ZipFile(archives/'val2017.zip') as z:
    for image in gt['images']:
        member='val2017/'+image['file_name'];info=z.getinfo(member);path=coco/member
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with z.open(member) as src,path.open('wb') as out:shutil.copyfileobj(src,out)
        assert path.stat().st_size==info.file_size and zlib.crc32(path.read_bytes())==info.CRC,member
print('Verified original weights, unchanged scorer, all 5000 images and official COCO80 GT.',flush=True)
PY

if ! python3 -c 'import venv,ensurepip' >/dev/null 2>&1; then
    apt-get update
    apt-get install -y python3-venv
fi
VENV="$WORK/.venv"
if ! test -x "$VENV/bin/python"; then
    python3 -m venv --system-site-packages "$VENV"
fi
PYTHON="$VENV/bin/python"
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export COCO2017_ROOT="$COCO" DETECTION_ENV_READY="$MODEL"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0 USE_FLAX=0
"$PYTHON" - "$WORK/runtime_constraints.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
pins=''.join(f'{name}=={version(name)}\n' for name in ['torch','torchvision'])
pins+='numpy==1.26.4\nPillow==12.3.0\ntransformers==4.51.3\ntimm==1.0.15\npycocotools==2.0.11\n'
Path(sys.argv[1]).write_text(pins)
print('Runtime constraints:',pins.replace('\n','; '))
PY
env -u PIP_BUILD_CONSTRAINT PIP_CONFIG_FILE=/dev/null PIP_CONSTRAINT="$WORK/runtime_constraints.txt" \
    "$PYTHON" -m pip install --index-url https://pypi.org/simple \
    'numpy==1.26.4' 'Pillow==12.3.0' 'transformers==4.51.3' 'timm==1.0.15' 'pycocotools==2.0.11'
"$PYTHON" - "$WORK/runtime_constraints.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np
import torch,torchvision,timm,transformers
from transformers import DetrConfig,DetrForObjectDetection,DetrImageProcessor
from pycocotools import mask as masks
for line in Path(sys.argv[1]).read_text().splitlines():
    name,expected=line.split('==',1)
    assert version(name)==expected,(name,version(name),expected)
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
assert hasattr(torch.serialization,'get_unsafe_globals_in_checkpoint')
a=np.arange(12,dtype=np.float32).reshape(3,4)
np.testing.assert_array_equal(torch.from_numpy(a).to('cuda:0').cpu().numpy(),a)
m=np.asfortranarray(np.array([[0,1],[1,0]],dtype=np.uint8))
np.testing.assert_array_equal(masks.decode(masks.encode(m)),m)
print('A100_DETR_PREFLIGHT_PASSED',torch.cuda.get_device_name(0),torch.__version__,torch.version.cuda)
PY

"$PYTHON" -u "$MODEL/sources/validate_a100.py"
RUN="$MODEL/result/a100_coco2017_val_$STAMP"
"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$WORK/detection/evaluate.py" --run-dir "$RUN"
"$PYTHON" - "$RUN" <<'PY'
from pathlib import Path
from importlib.metadata import version
import csv,hashlib,json,math,os,subprocess,sys
import torch
run=Path(sys.argv[1]);root=run.parents[1]
r=json.loads((run/'run.json').read_text())
m=json.loads((run/'standardized_detection/metrics.json').read_text())
gt=json.loads((run/'standardized_detection/annotations.json').read_text())
assert r['model']=='ciasimbaya/ObjectDetection' and r['device']=='cuda:0' and r['scope']=='full'
assert len(r['completed_image_ids'])==5000 and len(gt['annotations'])==36781 and len(gt['categories'])==80
rows=list(csv.DictReader((run/'forward_timings.csv').open()))
assert [int(x['image_id']) for x in rows]==r['completed_image_ids']
times=[float(x['forward_seconds']) for x in rows]
assert all(math.isfinite(x) and x>0 for x in times)
total=math.fsum(times);ms=1000*total/5000
assert total==r['timing']['total_forward_seconds'] and ms==r['timing']['average_forward_ms_per_image']
assert hashlib.sha256((run/'predictions.json').read_bytes()).hexdigest()==r['predictions_sha256']
validation=json.loads((root/'result/runtime_validation_a100.json').read_text())
assert validation['status']=='passed'
(run/'runtime_validation_a100.json').write_text(json.dumps(validation,indent=2)+'\n')
environment={name:version(name) for name in ['torch','torchvision','numpy','Pillow','transformers','timm','pycocotools']}
environment.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
                   physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],dtype='float32',batch_size=1,tf32=False)
(run/'a100_environment.json').write_text(json.dumps(environment,indent=2)+'\n')
with (run/'a100_requirements.txt').open('w') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
summary=f'''ciasimbaya/ObjectDetection | A100
Dataset: COCO2017 val2017; all 5000 images, 36781 GT, 80 classes.
Original DETR ResNet101-DC5; FP32, batch1, eager attention, TF32 disabled.
Input: short edge800, max long edge1333; 20 warmups excluded; no NMS.
AP: {m['metrics']['AP']*100:.6f}%
AP50: {m['metrics']['AP50']*100:.6f}%
Mean synchronized pure forward: {ms:.6f} ms/image
S5000 reference: AP 44.912680%, AP50 64.720608%, forward 59.293943 ms/image.
Run: {run}
'''
(run/'summary.txt').write_text(summary)
(root/'result/latest_a100_run.txt').write_text(str(run)+'\n')
print(summary)
PY
echo "A100_CIASIMBAYA_COMPLETED $RUN"
