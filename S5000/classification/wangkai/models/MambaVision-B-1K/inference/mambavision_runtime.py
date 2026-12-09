"""Pinned NVIDIA B model; only CUDA selective-scan import is redirected."""
import hashlib,importlib.util,json,sys,types
from pathlib import Path
from types import SimpleNamespace
import torch
from timm.data import create_transform
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
SOURCE_HASHES={'configuration_mambavision.py':'82cd1b02f10cf31f461dd163d831335c9233bc3b50b5f3c13d21032518d01c91','modeling_mambavision.py':'c89e731ff2337dcdf5fb3cd037a094e52851eac80d1a09d14c7ed2d18946d7d7'}
def load_upstream():
    for name,sha in SOURCE_HASHES.items():
        if hashlib.sha256((HERE/'upstream'/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Pinned upstream source hash mismatch: '+name)
    package_name='wk_mambavision_b_pinned'
    package=types.ModuleType(package_name)
    package.__path__=[str(HERE/'upstream')]
    sys.modules[package_name]=package
    cfg_name=package_name+'.configuration_mambavision'
    spec=importlib.util.spec_from_file_location(cfg_name,HERE/'upstream/configuration_mambavision.py')
    cfg_module=importlib.util.module_from_spec(spec);sys.modules[cfg_name]=cfg_module;spec.loader.exec_module(cfg_module)
    original=HERE/'upstream/modeling_mambavision.py'
    source=original.read_text()
    old='from mamba_ssm.ops.selective_scan_interface import selective_scan_fn'
    if source.count(old)!=1:raise ValueError('Unexpected selective scan import')
    source=source.replace(old,'from selective_scan_musa import selective_scan_fn')
    module=types.ModuleType(package_name+'.modeling_mambavision')
    module.__file__=str(original);module.__package__=package_name
    sys.modules[module.__name__]=module
    exec(compile(source,str(original),'exec'),module.__dict__)
    return module

class MambaImageProcessor:
    @classmethod
    def from_pretrained(cls,weights,**kwargs):
        return cls(json.loads((Path(weights)/'config.json').read_text()))
    def __init__(self,c):
        self.data_config=dict(input_size=(3,224,224),mean=tuple(c['mean']),std=tuple(c['std']),crop_pct=c['crop_pct'],crop_mode=c['crop_mode'],interpolation='bicubic')
        self.transform=create_transform(**self.data_config,is_training=False)
    def __call__(self,images,return_tensors='pt'):
        return {'pixel_values':self.transform(images).unsqueeze(0)}

class Network(torch.nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net;self.config=net.config
    def forward(self,pixel_values):
        return SimpleNamespace(logits=self.net(pixel_values)['logits'])

class MambaForImageClassification:
    @classmethod
    def from_pretrained(cls,weights,torch_dtype=torch.float32,**kwargs):
        if torch_dtype!=torch.float32:raise ValueError('Validated adaptation requires FP32')
        m=load_upstream();c=m.MambaVisionConfig.from_pretrained(weights,local_files_only=True)
        if c.num_labels!=1000 or c.depths!=[3,3,10,5] or c.dim!=128:raise ValueError('Expected MambaVision-B-1K configuration')
        net=m.MambaVisionModelForImageClassification(c)
        net.load_state_dict(load_file(str(Path(weights)/'model.safetensors'),device='cpu'),strict=True)
        return Network(net).to(dtype=torch_dtype),{}
