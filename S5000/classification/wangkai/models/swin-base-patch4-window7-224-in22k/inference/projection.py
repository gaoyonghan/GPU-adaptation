import hashlib,json
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import SwinForImageClassification

MAP_HASH="4fff66d6f337db6dd0b41d1b6c863e617f9400d37892df630eecfcfa50131aab"

def read_mapping():
    path=Path(__file__).resolve().parent/"map22kto1k.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MAP_HASH:
        raise ValueError("Official 22K to 1K mapping checksum mismatch")
    indices=[int(x) for x in path.read_text().split()]
    if len(indices)!=1000 or len(set(indices))!=1000 or min(indices)<0 or max(indices)>=21841:
        raise ValueError("Invalid mapping indices")
    return indices

class ProjectedSwin(torch.nn.Module):
    def __init__(self,net,indices):
        super().__init__()
        self.net=net
        self.native_indices=indices
        self.register_buffer("indices",torch.tensor(indices,dtype=torch.long))
        self.config=SimpleNamespace(num_labels=len(indices),id2label={i:net.config.id2label[j] for i,j in enumerate(indices)})
    def forward(self,pixel_values):
        native=self.net(pixel_values=pixel_values).logits
        if native.shape[-1]!=21841:
            raise ValueError("Expected native 21,841-class output")
        return SimpleNamespace(logits=native.index_select(1,self.indices),native_logits=native)

class ProjectedSwinForImageClassification:
    @classmethod
    def from_pretrained(cls,*args,**kwargs):
        net,info=SwinForImageClassification.from_pretrained(*args,**kwargs)
        if net.config.model_type!="swin" or net.config.num_labels!=21841:
            raise ValueError("Expected original IN22K Swin checkpoint")
        indices=read_mapping()
        indices=[j for i,j in enumerate(indices) if i!=850]
        return ProjectedSwin(net,indices),info
