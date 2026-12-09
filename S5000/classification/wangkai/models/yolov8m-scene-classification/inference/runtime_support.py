from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'runtime_state')
os.environ['MPLCONFIGDIR']=str(ROOT/'runtime_state/matplotlib')
import yaml
state=ROOT/'runtime_state';state.mkdir(exist_ok=True)
model_dir=ROOT.parent
settings_text=yaml.safe_dump({'datasets_dir':str(model_dir.parents[3]/'dataset'),'weights_dir':str(model_dir/'weights'),'runs_dir':str(model_dir/'result'),'sync':False,'uuid':0,'settings_version':'0.0.1'},sort_keys=False)
settings_file=state/'settings.yaml'
if not settings_file.exists() or settings_file.read_text()!=settings_text:
    tmp=state/f'settings.{os.getpid()}.tmp';tmp.write_text(settings_text);tmp.replace(settings_file)
# One configuration-path patch to the model-local original package; no network operations change.
f=ROOT/'runtime/ultralytics/yolo/utils/__init__.py'
s=f.read_text();patched=s.replace('USER_CONFIG_DIR = get_user_config_dir()  # Ultralytics settings dir','USER_CONFIG_DIR = Path(os.environ["YOLO_CONFIG_DIR"]) if os.environ.get("YOLO_CONFIG_DIR") else get_user_config_dir()  # model-local configuration')
if patched!=s:f.write_text(patched)
import torch
import numpy as np
from types import SimpleNamespace
from ultralytics.yolo.data.augment import classify_transforms

class Processor:
    def __init__(self):self.transform=classify_transforms(224)
    def __call__(self,images,return_tensors='pt'):
        bgr=np.asarray(images.convert('RGB'))[:,:,::-1].copy()
        return {'pixel_values':self.transform(bgr).unsqueeze(0)}

class NativeClassifier(torch.nn.Module):
    def __init__(self,weights,dtype=torch.float32):
        super().__init__()
        from download_weights import FILES,matches
        for n,(size,h) in FILES.items():
            if not matches(Path(weights)/n,size,h):raise ValueError(f'Checkpoint integrity failure: {n}')
        ck=torch.load(Path(weights)/'best.pt',map_location='cpu',weights_only=False)
        self.native=(ck.get('ema') or ck['model']).float().eval().to(dtype=dtype)
        names=self.native.names
        if isinstance(names,list):names=dict(enumerate(names))
        assert set(names)==set(range(64)) and len(set(names.values()))==64
        assert self.native.model[-1].linear.out_features==64
        self.config=SimpleNamespace(num_labels=64,id2label=names)
    def forward(self,pixel_values):
        return SimpleNamespace(logits=self.native(pixel_values))
