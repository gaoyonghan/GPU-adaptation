#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${HAZARD_WORK:-/workspace/construction-hazard-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
mkdir -p "$WORK" "$COCO"
WORK="$(cd -- "$WORK" && pwd -P)"
COCO="$(cd -- "$COCO" && pwd -P)"
SLUG=yihong1120-construction-hazard-detection
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$WORK/detection/ldx/models/$SLUG"
SCORER="$SRC/sources/upstream/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$MODEL"/{result,weights,sources/upstream}
exec > >(tee "$WORK/a100_${STAMP}.log") 2>&1
nvidia-smi

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${A100_GPU:-0}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true DETECTION_ENV_READY="$MODEL"
export YOLO_CONFIG_DIR="$MODEL/result/.cache/ultralytics"

PYTHON=''
for candidate in "${HAZARD_PYTHON:-}" \
    "$WORK/.venv-cu118/bin/python" \
    "${TRAFFIC_A100_WORK:-/workspace/traffic-accident-a100}/.venv-cu118/bin/python" \
    /workspace/enot-visdrone-a100/.venv-cu118/bin/python \
    /workspace/plane-a100-original/.venv-py310-cu118/bin/python \
    /workspace/football-a100-original/.venv-py310/bin/python
do
    [[ -x "$candidate" ]] || continue
    if "$candidate" - <<'PY' >>"$WORK/runtime_probe.log" 2>&1
from importlib.metadata import version
import cv2, filelock, matplotlib, numpy, packaging, PIL, psutil, requests, torch, torchvision, yaml
import pip
from pycocotools import mask

assert torch.__version__ == "2.6.0+cu118" and torchvision.__version__ == "0.21.0+cu118"
assert numpy.__version__ == "1.26.4" and version("opencv-python") == "4.11.0.86"
assert version("pycocotools") == "2.0.11"
assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
PY
    then
        PYTHON="$candidate"
        break
    fi
done
if [[ -z "$PYTHON" ]]; then
    printf 'No compatible A100 Python. Set HAZARD_PYTHON to an existing Python with Torch 2.6.0+cu118. See %s\n' "$WORK/runtime_probe.log" >&2
    exit 1
fi
printf 'Reusing CUDA runtime: %s\n' "$PYTHON"

OVERLAY="$WORK/.ultralytics-8.4.113"
WHEELS="$WORK/wheels"
mkdir -p "$WHEELS"
stage_wheel() {
    local name="$1" digest="$2"
    cp -- "$SRC/sources/$name" "$WHEELS/$name"
    printf '%s  %s\n' "$digest" "$WHEELS/$name" | sha256sum -c -
}
stage_wheel ultralytics-8.4.113-py3-none-any.whl 00cb74ea1b95a31c1dc2c79996298d86e7b1b8b76cd929cc19ba70de8fda79b7
stage_wheel nvidia_ml_py-13.615.71-py3-none-any.whl 959bf4adf6fe1308e4bd739e722236b0d1ec8392e2cefad33ff70c311380b9b6
packages=("$WHEELS/ultralytics-8.4.113-py3-none-any.whl" "$WHEELS/nvidia_ml_py-13.615.71-py3-none-any.whl")
if ! "$PYTHON" -c 'import polars, thop' >/dev/null 2>&1; then
    support=construction-ultralytics-support.zip
    stage_wheel "$support" da922856aba9bf8ab497421eb6138a304155b13ff11314a01be68e1ae40de9db
    "$PYTHON" -m zipfile -e "$WHEELS/$support" "$WHEELS"
    packages+=("$WHEELS"/polars-2.0.0-*.whl "$WHEELS"/polars_runtime_32-2.0.0-*.whl "$WHEELS"/ultralytics_thop-2.2.5-*.whl)
fi
env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_TARGET \
    PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install --no-index --no-deps \
    --upgrade --target "$OVERLAY" "${packages[@]}"
export PYTHONPATH="$OVERLAY"

cp -- "$SRC/inference.py" "$MODEL/"
cp -R --no-preserve=all "$SRC/inference" "$MODEL/"
cp -- "$SRC/weights/"{yolo26x.pt,class_names.txt,source_manifest.json} "$MODEL/weights/"
cp -- "$SRC/sources/"{validate_a100.py,report_a100.py} "$MODEL/sources/"
cp -- "${BASH_SOURCE[0]}" "$MODEL/sources/run_a100.sh"
cp -- "$SCORER" "$MODEL/sources/upstream/evaluate.py"
cp -- "$SCORER" "$WORK/detection/evaluate.py"

python3 - "$COCO" "$BUCKET_ROOT/dataset/COCO2017" "$MODEL" "$WORK/detection/evaluate.py" <<'PY'
from pathlib import Path
import hashlib,json,shutil,sys,zipfile,zlib
coco,source,model,scorer=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
assert sha(model/'weights/yolo26x.pt')=='e3d8ee5ca7ff00bbb888ee28f997952fa371a9f2904702c678e0a809fb43ce2c'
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
assert sum(a['category_id']==1 for a in gt['annotations'])==11004
assert len({a['image_id'] for a in gt['annotations'] if a['category_id']==1})==2693
print('Verified original YOLO26x, unchanged scorer, all 5000 COCO images and 11004 person GT.',flush=True)
PY

"$PYTHON" - <<'PY'
import numpy as np
import torch,torchvision,ultralytics,cv2
from pycocotools import mask as masks
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
assert torch.__version__=='2.6.0+cu118' and torchvision.__version__=='0.21.0+cu118'
assert np.__version__=='1.26.4' and ultralytics.__version__=='8.4.113' and cv2.__version__=='4.11.0'
assert torchvision.extension._has_ops()
a=np.arange(12,dtype=np.float32).reshape(3,4)
np.testing.assert_array_equal(torch.from_numpy(a).cuda().cpu().numpy(),a)
assert torchvision.ops.nms(torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]]),torch.tensor([.9,.8]),.5).tolist()==[0]
m=np.asfortranarray(np.array([[0,1],[1,0]],dtype=np.uint8))
np.testing.assert_array_equal(masks.decode(masks.encode(m)),m)
print('A100_NUMPY_TORCH_NMS_COCO_PREFLIGHT_PASSED',torch.cuda.get_device_name(0))
PY
export COCO2017_ROOT="$COCO"
"$PYTHON" -u "$MODEL/sources/validate_a100.py"
RUN="$MODEL/result/a100_coco2017_val_$STAMP"
"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$WORK/detection/evaluate.py" --run-dir "$RUN"
"$PYTHON" -u "$MODEL/sources/report_a100.py" --run-dir "$RUN"
