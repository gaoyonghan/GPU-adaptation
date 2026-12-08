#!/usr/bin/env bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/activate
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/opencv-runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -B - <<'PY_DEPS'
import platform
from importlib.metadata import version

assert platform.python_version() == "3.11.16", platform.python_version()
for package, required in {
    "torch": "2.7.1+cpu",
    "torch-npu": "2.7.1.post2",
    "torchvision": "0.22.1+cpu",
}.items():
    actual = version(package)
    if actual != required:
        raise SystemExit(f"{package} requires {required}, found {actual}")
print("Ascend 910B npu-e07 environment verified.")
PY_DEPS
