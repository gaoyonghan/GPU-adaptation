from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

root = Path("/data/zhoujianjie")
setup = root / "environment_setup"
model = TASK_ROOT / 'zhoujianjie/models/microsoft__LLM2CLIP-EVA02-L-14-336'
out = Path(__file__).resolve().parent
bootstrap = model / "inference/bootstrap.py"
for candidate in (out, bootstrap, setup / "cache", setup / "tmp"):
    if not (candidate.resolve().is_relative_to(root) or candidate.resolve().is_relative_to(TASK_ROOT)):
        raise RuntimeError(f"Path outside project: {candidate}")
os.chdir(root)
sys.dont_write_bytecode = True
os.environ.update(
    NATIVE_OUTPUT=str(out), TMPDIR=str(setup / "tmp"), HF_HOME=str(setup / "cache"),
    HF_MODULES_CACHE=str(setup / "cache/modules"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    XDG_CACHE_HOME=str(out / "cache"), XDG_CONFIG_HOME=str(out / "config"),
    TORCH_HOME=str(out / "cache/torch"), TRITON_CACHE_DIR=str(out / "cache/triton"),
    CUDA_CACHE_PATH=str(out / "cache/cuda"), PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0",
)
(setup / "tmp").mkdir(exist_ok=True)
sys.modules["apex"] = None
print("Using EVA-CLIP's built-in PyTorch LayerNorm fallback in this process.", flush=True)
if sys.argv[1:] == ["--execute"]:
    sys.argv = [str(bootstrap)]
    runpy.run_path(str(bootstrap), run_name="__main__")
    raise SystemExit(0)
if sys.argv[1:] == ["--preflight-only"]:
    sys.argv = [str(bootstrap), "--preflight-only"]
    runpy.run_path(str(bootstrap), run_name="__main__")
    raise SystemExit(0)

subprocess.run([sys.executable, "-u", __file__, "--preflight-only"], check=True)
gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
if gpu:
    raise RuntimeError("GPU already has a compute process")
start = time.perf_counter()
subprocess.run([sys.executable, "-u", __file__, "--execute"], check=True)
result = json.loads((out / "metrics.json").read_text())
if not all((out / name).is_file() for name in ("predictions.pt", "timing.json")):
    raise RuntimeError("Missing output files")
if result["status"] != "accepted":
    raise RuntimeError("Measured metrics did not satisfy the pinned acceptance threshold")
completion = {
    "status": "completed",
    "model_id": "microsoft/LLM2CLIP-EVA02-L-14-336",
    "metrics_path": str(out / "metrics.json"),
    "predictions_path": str(out / "predictions.pt"),
    "runtime_adjustment": "Built-in EVA-CLIP LayerNorm fallback with the incompatible Apex extension unavailable to this process",
    "execution_seconds": time.perf_counter() - start,
}
(out / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
print(json.dumps(completion), flush=True)
