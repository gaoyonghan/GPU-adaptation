#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
WORK="${SOCCERNET_A100_WORK:-/workspace/rfdetr-soccernet-a100}"
mkdir -p "$WORK"
WORK="$(cd -- "$WORK" && pwd -P)"
SRC="$BUCKET_ROOT/detection/ludongxiao/models/rfdetr-soccernet"
HISTORY="$SRC/result/history/full_test_s5000"
DATA_SRC="$BUCKET_ROOT/dataset/soccernet-tracking-2023-test"
DATA="$WORK/data/soccernet_test"
ARCHIVE="$WORK/downloads/soccernet_test.zip"
RUN="$WORK/results/full_test_a100_$(date -u +%Y%m%dT%H%M%S_%NZ)_$$"

exec 9>"$WORK/.a100-run.lock"
flock -x 9
cd "$WORK"
mkdir -p model baseline_s5000 vendor "$DATA" downloads
nvidia-smi -L
cp "$SRC/sources/"{eval_rfdetr.py,rfdetr_runtime.py,prepare_dataset.py,compare_results.py,requirements_a100.txt,rfdetr-1.2.1-py3-none-any.whl} .
cp "$SRC/weights/"{model.safetensors,network_config.json,provenance.json} model/
cp "$HISTORY/"{metrics.json,input_manifest.json} baseline_s5000/
cp "$DATA_SRC/"{annotations.json,provenance.json} "$DATA/"
sha256sum --strict -c <<'SHA'
9a4218180c67e7bb76a4ebb489a08257beaedbe42daeafb0962871a2142feb43  eval_rfdetr.py
898ce07fd0bcaa6ed88189e791569330d0ddd77b9e5865809b67497b62677143  rfdetr_runtime.py
33b2c2a24bf18f2f3074e5c0b16970320b1feeac019d9d5e9a1e056414adb4b3  prepare_dataset.py
f3ef16280bee8bccc6362795aa590d83891b0982b6e5945967f942f4acf8f8d5  compare_results.py
734a0499269d6525d9856aa6ef6fdd717e91a68b1dab5f17c4cd269879dcee5a  requirements_a100.txt
ebbb201b25d0fd422d7cff02cdd75eddbe7221056f904b8e017821491cd460ca  rfdetr-1.2.1-py3-none-any.whl
d03c0982e9ed04bab483eca2837f2b4ca72bee6dd2109d12fafb506f893616f6  model/model.safetensors
97f422411ce856494a50a2c64d514d65a8c86b3b8abe8a78dc717671c097d80b  model/network_config.json
68f3b1d43bc3e9572b3f2f8b0f36275d87bd3d0ca94463ba28b7b55837733286  model/provenance.json
dc815673cb228f3e0776e364ef26a5a6962fd5dd09c17a7c561f189111fa0ef8  baseline_s5000/metrics.json
3651efb1a43cb1eaafaa56b7067e3d27f63ebc1e05d6c18aebc979e884743b70  baseline_s5000/input_manifest.json
49b43cde18d24b9a82fe5d9d7fb650ba867c3d6883d26cf397561f63035a6bd7  data/soccernet_test/annotations.json
06f6f0ebcf111e0cca4fc3b03c0a31b725771b48f553d3b8dc7d2cb468ca0750  data/soccernet_test/provenance.json
SHA

unset PYTHONPATH PYTHONHOME
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

with ZipFile("rfdetr-1.2.1-py3-none-any.whl") as wheel:
    wheel.extractall("vendor")

runtime = Path("rfdetr_runtime.py")
code = runtime.read_text()
start = code.index("    global _TV_SCHEMA\n")
end = code.index("    # Bypass only", start)
code = code[:start] + "    import torchvision\n" + code[end:]
code = code.replace("    elif name.startswith('cuda'):\n",
                    "    elif name.startswith('cuda'):\n        if not torch.cuda.is_available():\n            raise RuntimeError('CUDA unavailable')\n")
compile(code, str(runtime), "exec")
runtime.write_text(code)

evaluator = Path("eval_rfdetr.py")
code = evaluator.read_text()
changes = {
    "else 'CPU',": "else torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',",
    "'musa_visible_devices':os.environ.get('MUSA_VISIBLE_DEVICES')": "'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')",
    'MUSA_VISIBLE_DEVICES={metrics["musa_visible_devices"]}': 'CUDA_VISIBLE_DEVICES={metrics["cuda_visible_devices"]}',
    "os.environ.get('MUSA_VISIBLE_DEVICES'),flush=True": "os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True",
}
for old, new in changes.items():
    assert code.count(old) == 1, old
    code = code.replace(old, new)
compile(code, str(evaluator), "exec")
evaluator.write_text(code)
PY

if [[ ! -s "$DATA/.archive-extracted" || ! -d "$DATA/test" ]]; then
    digest=46b248735ac068abc8c0d53c7a868826fa73a9b3b633295c6957f04bb7576716
    if [[ ! -f "$ARCHIVE" ]] || ! printf '%s  %s\n' "$digest" "$ARCHIVE" | sha256sum -c -; then
        echo "Copying the original 8.71 GB SoccerNet test archive from the bucket..."
        cp "$DATA_SRC/soccernet_test.zip" "$ARCHIVE.partial"
        printf '%s  %s\n' "$digest" "$ARCHIVE.partial" | sha256sum -c -
        mv -- "$ARCHIVE.partial" "$ARCHIVE"
    fi
    python3 prepare_dataset.py "$ARCHIVE"
    printf '%s\n' "$digest" > "$DATA/.archive-extracted"
fi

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
export CUDA_VISIBLE_DEVICES="${A100_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MPLBACKEND=Agg
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

pip_install() {
    env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT -u PIP_EXTRA_INDEX_URL \
        PIP_CONFIG_FILE=/dev/null "$PYTHON" -m pip install "$@"
}
pip_install --index-url https://download.pytorch.org/whl/cu118 \
    'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118'
printf '%s\n' 'torch==2.6.0+cu118' 'torchvision==0.21.0+cu118' > framework_constraints.txt
pip_install --index-url https://pypi.org/simple -c framework_constraints.txt -r requirements_a100.txt

"$PYTHON" - <<'PY'
import torch
import torchvision
from pycocotools import mask
from rfdetr_runtime import configure_device, network_imports

assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
assert torchvision.extension._has_ops()
configure_device("cuda:0")
network_imports()
print("A100 runtime ready:", torch.cuda.get_device_name(0), torch.__version__)
PY

"$PYTHON" -u eval_rfdetr.py --device cuda:0 --size 560 --warmup 20 --workers 4 --output "$RUN"
"$PYTHON" compare_results.py "$RUN"
"$PYTHON" -m pip freeze > "$RUN/a100_requirements.txt"

"$PYTHON" - "$RUN" "$SRC/result" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

source, results = map(Path, sys.argv[1:])
assert source.name.startswith("full_test_a100_")
metrics = json.loads((source / "metrics.json").read_text())
assert metrics["model"] == "julianzu9612/RFDETR-Soccernet" and metrics["device"] == "cuda:0"
assert metrics["dataset"] == "SoccerNet/SN-Tracking-2023" and metrics["split"] == "test"
assert metrics["full_split"] and metrics["actual_images"] == 36750
assert metrics["prediction_count"] == 11025000
assert json.loads((source / "comparison_verification.json").read_text())["passed"]
assert (source / "predictions_coco.json").is_file()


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
