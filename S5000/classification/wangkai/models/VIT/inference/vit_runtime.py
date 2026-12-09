from pathlib import Path
from types import SimpleNamespace
import torch
from torchvision import models, transforms

class AutoImageProcessor:
    @classmethod
    def from_pretrained(cls, *args, **kwargs): return cls()
    def __init__(self):
        self.transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()])
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values":self.transform(images).unsqueeze(0)}

class QualcommVIT(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net=net
        self.config=SimpleNamespace(num_labels=1000,id2label=dict(enumerate(models.ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"])))
        self.register_buffer("mean",torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
        self.register_buffer("std",torch.tensor([.229,.224,.225]).reshape(1,3,1,1))
    def forward(self,pixel_values):
        return SimpleNamespace(logits=self.net((pixel_values-self.mean)/self.std))

class VITForImageClassification:
    # Adapter for the common project loop; the actual model is torchvision ViT-B/16.
    @classmethod
    def from_pretrained(cls, weights, torch_dtype=torch.float32, **kwargs):
        net=models.vit_b_16(weights=None)
        state=torch.load(Path(weights)/"vit_b_16-c867db91.pth",map_location="cpu",weights_only=True)
        net.load_state_dict(state,strict=True)
        return QualcommVIT(net).to(dtype=torch_dtype), {}
