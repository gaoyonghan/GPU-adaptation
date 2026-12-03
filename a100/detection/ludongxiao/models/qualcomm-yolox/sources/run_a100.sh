#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${YOLOX_WORK:-/workspace/qualcomm-yolox-a100}"
COCO="${COCO2017_ROOT:-/workspace/datasets/coco2017}"
mkdir -p "$WORK" "$COCO"
WORK="$(cd -- "$WORK" && pwd -P)"
COCO="$(cd -- "$COCO" && pwd -P)"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/qualcomm-yolox"
MODEL="$WORK/detection/ldx/models/qualcomm-yolox"
EVALUATOR_SOURCE="$SRC/result/coco2017_val_20261125T014808_300283Z/evaluation_sources/upstream/evaluate.py"
SCORER="$WORK/detection/evaluate.py"
STAMP="$(date -u +%Y%m%dT%H%M%S)_$$"
ASSET=yolox-onnx-float
mkdir -p "$MODEL/result" "$MODEL/inference" "$MODEL/weights/$ASSET/yolox_onnx"
exec > >(tee "$WORK/a100_${STAMP}.log") 2>&1
echo "Starting Qualcomm YOLO-X on A100; work directory: $WORK"
nvidia-smi -L
cp "$SRC/inference.py" "$MODEL/"
cp "$SRC/inference/"{adapter,coco_output,graph_runtime,runner,validate_runtime}.py "$MODEL/inference/"
cp "$SRC/weights/source_manifest.json" "$MODEL/weights/"
cp "$SRC/weights/$ASSET/"{labels.txt,metadata.json} "$MODEL/weights/$ASSET/"
cp "$SRC/weights/$ASSET/yolox_onnx/"{yolox.onnx,yolox.data} "$MODEL/weights/$ASSET/yolox_onnx/"
cp "$EVALUATOR_SOURCE" "$SCORER"

unset PYTHONPATH PYTHONHOME
python3 - "$SCORER" "$COCO" "$BUCKET_ROOT/dataset/COCO2017" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
from zipfile import ZipFile
import zlib

scorer, coco, mounted_dataset = map(Path, sys.argv[1:])

def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()

def verify(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"SHA256 mismatch: {path}")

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
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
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
    'onnx==1.18.0' 'onnxruntime==1.22.1' 'numpy==1.26.4' \
    'pillow==12.3.0' 'scipy==1.15.3' 'pycocotools==2.0.11'

RUN="$MODEL/result/a100_coco2017_val_$STAMP"
export YOLOX_A100_RUN="$RUN"
"$PYTHON" - <<'PY'
import torch,torchvision,onnx,onnxruntime
assert torch.cuda.is_available(), 'CUDA unavailable; check NVIDIA driver and CUDA image'
assert 'A100' in torch.cuda.get_device_name(0), 'Selected GPU is not an A100'
assert onnx.__version__=='1.18.0' and onnxruntime.__version__=='1.22.1'
print('GPU:',torch.cuda.get_device_name(0),'torch:',torch.__version__,'torchvision:',torchvision.__version__,'CUDA:',torch.version.cuda)
PY

# Only adapt local metadata and the original strict validator for CUDA.
# Original ONNX tensors, graph_runtime.py, preprocessing and score policy stay unchanged.
"$PYTHON" - "$MODEL" <<'PY'
from pathlib import Path
import ast,hashlib,json,sys
root=Path(sys.argv[1]); records={}
def adapt(relative,convert):
    path=root/relative; old=path.read_text(); new=convert(old)
    ast.parse(new); path.write_text(new)
    records[relative]=dict(original_sha256=hashlib.sha256(old.encode()).hexdigest(),a100_sha256=hashlib.sha256(new.encode()).hexdigest())
def adapter(s):
    old='Original Qualcomm ONNX nodes and external initializer tensors executed with PyTorch/MUSA; not Qualcomm QNN or ONNX Runtime MUSA EP'
    assert s.count(old)==1
    return s.replace(old,'Original Qualcomm ONNX nodes and external initializer tensors executed with PyTorch on the selected device; CUDA for A100 inference; not QNN or ONNX Runtime CUDA EP')
adapt('inference/adapter.py',adapter)
def runner(s):
    old='Synchronized original Qualcomm YOLOX ONNX graph executed with PyTorch/MUSA'
    assert s.count(old)==1
    return s.replace(old,'Synchronized original Qualcomm YOLOX ONNX graph executed with PyTorch/CUDA')
adapt('inference/runner.py',runner)
def validator(s):
    s=s.replace('import torch_musa\n','')
    s=s.replace('torch_musa=torch_musa.__version__','cuda_runtime=torch.version.cuda')
    old="annotation = ROOT.parents[3] / 'dataset/coco2017/annotations/instances_val2017.json'"
    assert s.count(old)==1
    s=s.replace(old,"annotation = Path(os.environ['COCO2017_ROOT']) / 'annotations/instances_val2017.json'")
    return s.replace('musa','cuda').replace('MUSA','CUDA').replace('mudnn','cudnn')
adapt('inference/validate_runtime.py',validator)
records['inference/graph_runtime.py']=dict(unchanged_sha256=hashlib.sha256((root/'inference/graph_runtime.py').read_bytes()).hexdigest())
(root/'result/a100_code_adaptation.json').write_text(json.dumps(records,indent=2)+'\n')
print('Local CUDA metadata/validation adaptation saved; original graph executor unchanged.')
PY
export COCO2017_ROOT="$COCO"
"$PYTHON" -u "$MODEL/inference/validate_runtime.py"
"$PYTHON" - "$MODEL" <<'PY'
from pathlib import Path
import json,sys
r=json.loads((Path(sys.argv[1])/'result/runtime_validation.json').read_text())
assert r['status']=='passed' and r['device_name'].find('A100')>=0
print('ONNX Runtime CPU / PyTorch CPU / A100 CUDA comparisons passed; starting full run.')
PY

"$PYTHON" -u "$MODEL/inference.py" --device cuda:0 --dataset "$COCO" --warmup 20 --output-dir "$RUN"
"$PYTHON" -u "$WORK/detection/evaluate.py" --run-dir "$RUN"
cp "$MODEL/result/runtime_validation.json" "$MODEL/result/a100_code_adaptation.json" "$RUN/"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"
"$PYTHON" - <<'PY'
from pathlib import Path
import csv,hashlib,json,math,os,torch,torchvision,onnx,onnxruntime
run=Path(os.environ['YOLOX_A100_RUN'])
r=json.loads((run/'run.json').read_text()); m=json.loads((run/'standardized_detection/metrics.json').read_text())
assert r['device']=='cuda:0' and r['scope']=='full' and len(r['completed_image_ids'])==5000
assert len(r['categories'])==80 and m['scope']['categories']==80
with (run/'forward_timings.csv').open() as stream:seconds=[float(row['forward_seconds']) for row in csv.DictReader(stream)]
assert len(seconds)==5000 and all(math.isfinite(s) and s>0 for s in seconds)
ms=1000*math.fsum(seconds)/5000
assert math.isclose(ms,r['timing']['average_forward_ms_per_image'],rel_tol=0,abs_tol=1e-12)
env=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,torchvision=torchvision.__version__,
    onnx=onnx.__version__,onnxruntime=onnxruntime.__version__,cuda=torch.version.cuda,selected_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
    inference_sha256=hashlib.sha256((run.parents[1]/'inference.py').read_bytes()).hexdigest())
(run/'a100_environment.json').write_text(json.dumps(env,indent=2)+'\n')
summary=f'''qualcomm/Yolo-X | A100
COCO2017 val2017: all 5000 images, all 80 original COCO categories.
Original Qualcomm FP32 ONNX graph with external data, executed by PyTorch/CUDA; FP32, batch1, 640x640, TF32 disabled; 20 warmups excluded.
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
