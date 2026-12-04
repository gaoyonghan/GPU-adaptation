"""Load the shared A100 Python packages for the Urban1K evaluator."""
import importlib.util
import os
from pathlib import Path
import runpy
import sys

owner = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(owner))
for environment in reversed(("zeroshot-llm2clip", "zeroshot-mme5", "zeroshot-main")):
    sys.path.insert(0, str(owner / ".venvs" / environment / "lib/python3.10/site-packages"))

os.environ.update(USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  PYTHONDONTWRITEBYTECODE="1")
find_spec = importlib.util.find_spec


def available(name, package=None):
    if name.split(".")[0] in {"flash_attn", "deepspeed", "transformer_engine"}:
        return None
    return find_spec(name, package)


importlib.util.find_spec = available
runpy.run_path(str(Path(__file__).with_name("llm2clip_native.py")), run_name="__main__")
