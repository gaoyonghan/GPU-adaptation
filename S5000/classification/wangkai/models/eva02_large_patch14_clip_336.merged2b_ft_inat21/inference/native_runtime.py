import json
from pathlib import Path
from types import SimpleNamespace
import torch,timm
from safetensors.torch import load_file
from timm.data import resolve_model_data_config,create_transform
from timm.layers import set_fused_attn

def read_config(weights):
    c=json.loads((Path(weights)/"config.json").read_text())
    if c["architecture"]!="eva02_large_patch14_clip_336" or c["num_classes"]!=10000 or len(c["label_names"])!=10000:
        raise ValueError("Incorrect iNaturalist 2021 checkpoint")
    return c

class Processor:
    @classmethod
    def from_pretrained(cls,weights,**kwargs):return cls(read_config(weights))
    def __init__(self,c):
        self.data_config=resolve_model_data_config(None,pretrained_cfg=c["pretrained_cfg"],use_test_size=True)
        if tuple(self.data_config["input_size"])!=(3,336,336) or self.data_config["crop_pct"]!=1.0 or self.data_config["interpolation"]!="bicubic":
            raise ValueError("Unexpected native evaluation preprocessing")
        self.transform=create_transform(**self.data_config,is_training=False)
    def __call__(self,images,return_tensors="pt"):
        return {"pixel_values":self.transform(images).unsqueeze(0)}

class Network(torch.nn.Module):
    def __init__(self,net,c):
        super().__init__();self.net=net
        self.config=SimpleNamespace(num_labels=10000,id2label=dict(enumerate(c["label_names"])))
    def forward(self,pixel_values):return SimpleNamespace(logits=self.net(pixel_values))

class Classifier:
    @classmethod
    def from_pretrained(cls,weights,torch_dtype=torch.float32,**kwargs):
        c=read_config(weights)
        set_fused_attn(False)
        net=timm.create_model(c["architecture"],pretrained=False,pretrained_cfg=c["pretrained_cfg"],
              num_classes=c["num_classes"],global_pool=c["global_pool"],**c.get("model_args",{}))
        net.load_state_dict(load_file(Path(weights)/"model.safetensors",device="cpu"),strict=True)
        if net.head.out_features!=10000:raise ValueError("Original 10000-class head required")
        return Network(net,c).to(dtype=torch_dtype),{}
