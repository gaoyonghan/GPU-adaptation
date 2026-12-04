"""Run the original Urban1K evaluation with assets from the shared project."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from datetime import datetime, timezone

model = Path(__file__).resolve().parents[2]
root = model.parents[1]
bootstrap = model / "inference/bootstrap.py"
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
out = Path(os.environ.get("NATIVE_OUTPUT", model / "result" / f"urban1k_{stamp}")).resolve()
os.chdir(root)
sys.dont_write_bytecode = True
os.environ.update(
    NATIVE_OUTPUT=str(out), TMPDIR=str(out / "tmp"), HF_HOME=str(out / "cache/hf"),
    HF_MODULES_CACHE=str(out / "cache/hf/modules"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    XDG_CACHE_HOME=str(out / "cache"), XDG_CONFIG_HOME=str(out / "config"),
    TORCH_HOME=str(out / "cache/torch"), TRITON_CACHE_DIR=str(out / "cache/triton"),
    CUDA_CACHE_PATH=str(out / "cache/cuda"), PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0",
)
sys.modules["apex"] = None

if sys.argv[1:] == ["--execute"]:
    (out / "tmp").mkdir(parents=True, exist_ok=True)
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
out.mkdir(parents=True, exist_ok=False)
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
    "vision_attention_backend": result["vision_attention_backend"],
    "execution_seconds": time.perf_counter() - start,
}
(out / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
print(json.dumps(completion), flush=True)
