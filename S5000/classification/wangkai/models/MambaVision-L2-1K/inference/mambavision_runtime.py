import hashlib,importlib.util,json,sys,types
from pathlib import Path
from types import SimpleNamespace
import torch
from timm.data import create_transform
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
def load_upstream():
    original=HERE/"upstream/modeling_mambavision.py"
    data=original.read_bytes()
    if hashlib.sha256(data).hexdigest()!="7ce8c4831ceb4f72df727d8bf31b3d918d901cc214d36eebad2edff19319e03e":
        raise ValueError("Pinned upstream source hash mismatch")
    sys.path.insert(0,str(HERE/"upstream"))
    old="from mamba_ssm.ops.selective_scan_interface import selective_scan_fn"
    source=data.decode()
    if source.count(old)!=1: raise ValueError("Unexpected selective scan import")
    source=source.replace(old,"from selective_scan_musa import selective_scan_fn")
    module=types.ModuleType("wk_pinned_mambavision")
    module.__file__=str(original)
    exec(compile(source,str(original),"exec"),module.__dict__)
    return module

class MambaImageProcessor:
    @classmethod
    def from_pretrained(cls,weights,**kwargs):
        return cls(json.loads((Path(weights)/"config.json").read_text()))
    def __init__(self,c):
        self.data_config=dict(input_size=(3,224,224),mean=tuple(c["mean"]),std=tuple(c["std"]),
                              crop_pct=c["crop_pct"],crop_mode=c["crop_mode"],interpolation="bicubic")
        self.transform=create_transform(**self.data_config,is_training=False)
    def __call__(self,images,return_tensors="pt"):
        return {"pixel_values":self.transform(images).unsqueeze(0)}

class Network(torch.nn.Module):
    def __init__(self,net):
        super().__init__(); self.net=net; self.config=net.config
    def forward(self,pixel_values):
        return SimpleNamespace(logits=self.net(pixel_values)["logits"])

class MambaForImageClassification:
    @classmethod
    def from_pretrained(cls,weights,torch_dtype=torch.float32,**kwargs):
        m=load_upstream()
        c=m.MambaVisionConfig.from_pretrained(weights,local_files_only=True)
        if c.num_labels!=1000: raise ValueError("Expected 1000 classes")
        net=m.MambaVisionModelForImageClassification(c)
        net.load_state_dict(load_file(Path(weights)/"model.safetensors",device="cpu"),strict=True)
        return Network(net).to(dtype=torch_dtype),{}
