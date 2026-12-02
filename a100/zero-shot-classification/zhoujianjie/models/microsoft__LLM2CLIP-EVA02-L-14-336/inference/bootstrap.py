import sys,os,runpy,importlib.util
from pathlib import Path
r=Path(__file__).resolve().parents[5]
assert (r/'zero-shot-classification').is_dir(), 'project root mapping incorrect'
sys.path[:0]=[str(r.parent/'.venvs/zeroshot-llm2clip/lib/python3.10/site-packages'),str(r.parent/'.venvs/zeroshot-mme5/lib/python3.10/site-packages'),str(r.parent/'.venvs/zeroshot-main/lib/python3.10/site-packages')]
os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
f=importlib.util.find_spec
importlib.util.find_spec=lambda name,package=None:None if name.split('.')[0] in {'flash_attn','deepspeed','transformer_engine'} else f(name,package)
args=sys.argv[1:];sys.argv=['llm2clip']+args
runpy.run_path(str(Path(__file__).with_name('llm2clip_native.py')),run_name='__main__')
