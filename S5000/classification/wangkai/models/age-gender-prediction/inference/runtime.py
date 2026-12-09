from pathlib import Path
from types import SimpleNamespace
import hashlib
import torch
from transformers import ViTConfig,ViTModel

SOURCE_HASH="d38405abd73b4193b938a51a7fe2aa39f320ef9c321e4408534123d341ed62ac"
source=Path(__file__).with_name("model.py")
if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_HASH:raise ValueError("Upstream model source checksum mismatch")
from model import AgeGenderViTModel

class DualOutput(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        self.config=SimpleNamespace(num_labels=2,id2label={0:"Male",1:"Female"})
    def forward(self,pixel_values):
        native=self.net(pixel_values=pixel_values).logits
        if native.shape[-1]!=2:raise ValueError("Unexpected dual-head output")
        return SimpleNamespace(age_raw=native[:,0],female_probability=native[:,1])

class AgeGenderForEvaluation:
    @classmethod
    def from_pretrained(cls,weights,torch_dtype=torch.float32,**kwargs):
        config=ViTConfig.from_pretrained(weights,local_files_only=True)
        state=torch.load(Path(weights)/"pytorch_model.bin",map_location="cpu",weights_only=True,mmap=True)
        with torch.device("meta"):
            net=AgeGenderViTModel(config)
            # Released weights contain a ViT pooler, absent in current model.py.
            # Keep and strictly load it; the published forward still uses CLS features.
            net.vit=ViTModel(config,add_pooling_layer=True)
            # Current source adds an unused pipeline classifier absent in trained weights.
            del net.classifier
        net.load_state_dict(state,strict=True,assign=True)
        return DualOutput(net).to(dtype=torch_dtype),{}
