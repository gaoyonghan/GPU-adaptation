from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
import os,sys,runpy
from pathlib import Path
root=(Path(__file__).resolve().parents[4])
os.chdir(root)
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/'.venvs/zeroshot-metaclip2/lib/python3.10/site-packages'))
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
import importlib.util
_original_find_spec = importlib.util.find_spec
_disabled_optional = {"flash_attn", "deepspeed", "transformer_engine"}
def _find_spec(name, package=None):
    if name.split(".")[0] in _disabled_optional:
        return None
    return _original_find_spec(name, package)
importlib.util.find_spec = _find_spec
import transformers.utils.import_utils as iu
import transformers.utils as tu
# Broken optional system CUDA extension; this run does not request flash_attention_2.
iu.is_flash_attn_2_available=lambda:False
tu.is_flash_attn_2_available=lambda:False
if "--check-imports" in sys.argv:
    from transformers import CLIPModel, AutoModel, AutoProcessor
    import open_clip, pyarrow, openpyxl
    print("MODEL_CLASS_IMPORTS_OK", flush=True)
    raise SystemExit(0)
model_id="openai/clip-vit-base-patch32"
if "--model-id" in sys.argv:
    i=sys.argv.index("--model-id")
    model_id=sys.argv[i+1]
    del sys.argv[i:i+2]
entry=TASK_ROOT / 'zhoujianjie/models'/model_id.replace("/","__")/"inference.py"
sys.argv=[str(entry)]+sys.argv[1:]
runpy.run_path(str(entry),run_name='__main__')
