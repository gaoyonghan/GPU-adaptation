import json
from pathlib import Path
from types import SimpleNamespace
import torch
import timm
from timm.data import resolve_model_data_config,create_transform,ImageNetInfo
from safetensors.torch import load_file

def read_config(weights):
    config=json.loads((Path(weights)/"config.json").read_text())
    if config["architecture"]!="resnet18" or config["num_classes"]!=1000 or config["pretrained_cfg"]["tag"]!="a1_in1k":
        raise ValueError("Expected original resnet18 A1 IN1K config")
    return config

class TimmImageProcessor:
    @classmethod
    def from_pretrained(cls,weights,**kwargs):
        return cls(read_config(weights))
    def __init__(self,config):
        self.data_config=resolve_model_data_config(None,pretrained_cfg=config["pretrained_cfg"],use_test_size=True)
        if tuple(self.data_config["input_size"])!=(3,288,288) or self.data_config["crop_pct"]!=1.0:
            raise ValueError("Unexpected test size or crop percentage")
        self.transform=create_transform(**self.data_config,is_training=False)
    def __call__(self,images,return_tensors="pt"):
        pixels=self.transform(images)
        if tuple(pixels.shape)!=(3,288,288) or not pixels.isfinite().all():raise ValueError("Invalid transformed image")
        return {"pixel_values":pixels.unsqueeze(0)}

class TimmNetwork(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        info=ImageNetInfo()
        self.config=SimpleNamespace(num_labels=1000,id2label={i:info.index_to_label_name(i) for i in range(1000)})
    def forward(self,pixel_values):
        return SimpleNamespace(logits=self.net(pixel_values))

class TimmForImageClassification:
    @classmethod
    def from_pretrained(cls,weights,torch_dtype=torch.float32,**kwargs):
        config=read_config(weights)
        net=timm.create_model(config["architecture"],pretrained=False,pretrained_cfg=config["pretrained_cfg"],num_classes=1000)
        net.load_state_dict(load_file(Path(weights)/"model.safetensors",device="cpu"),strict=True)
        return TimmNetwork(net).to(dtype=torch_dtype),{}
