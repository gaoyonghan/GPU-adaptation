"""Load the original SigLIP/DINOv2 checkpoint with inference-only LoRA layers."""

import numpy as np
import timm
import torch
from torch import nn
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor
from transformers import SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel


class SiglipLoRA(nn.Module):
    def __init__(self, layer, rank, scale):
        super().__init__()
        self.base_layer = layer
        self.lora_A = nn.ModuleDict({"default": nn.Linear(layer.in_features, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, layer.out_features, bias=False)})
        self.scale = scale

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, values):
        base = self.base_layer(values)
        first = self.lora_A["default"]
        adapted = self.lora_B["default"](first(values.to(first.weight.dtype))) * self.scale
        return (base + adapted).to(base.dtype)


class DinoLoRA(nn.Module):
    def __init__(self, layer, rank, scale):
        super().__init__()
        self.original = layer
        self.lora_A = nn.Linear(layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, layer.out_features, bias=False)
        self.scale = scale

    def forward(self, values):
        return self.original(values) + self.lora_B(self.lora_A(values)) * self.scale


class SiglipWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = model

    def forward(self, **inputs):
        return self.base_model.model(**inputs)


class BinaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(2176), nn.Linear(2176, 512), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(512, 256), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, features):
        return self.head(features).squeeze(-1)


class Detector(nn.Module):
    def __init__(self, siglip, dino):
        super().__init__()
        self.siglip = SiglipWrapper(siglip)
        self.dinov2 = dino
        self.classifier = BinaryHead()

    def forward(self, siglip_pixels, dinov2_pixels):
        siglip = self.siglip(pixel_values=siglip_pixels).pooler_output.float()
        dino = self.dinov2(dinov2_pixels)
        return self.classifier(torch.cat([siglip, dino], dim=-1))


def load_model(weights):
    allowed = [(np.core.multiarray.scalar, "numpy._core.multiarray.scalar"),
               np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(weights / "pytorch_model.pt", weights_only=True, mmap=True, map_location="cpu")
    config = payload["config"]
    rank = config["lora_rank"]
    scale = config["lora_alpha"] / rank
    model_config = SiglipVisionConfig.from_pretrained(weights / "siglip2_config", local_files_only=True)
    siglip = SiglipVisionModel(model_config).to(dtype=torch.bfloat16)
    for block in siglip.vision_model.encoder.layers:
        for name in ("q_proj", "v_proj"):
            attention = block.self_attn
            setattr(attention, name, SiglipLoRA(getattr(attention, name), rank, scale))
    size = config["image_size"]
    dino = timm.create_model(config["dinov2_model"], pretrained=False, num_classes=0, img_size=size)
    for block in dino.blocks:
        block.attn.qkv = DinoLoRA(block.attn.qkv, rank, scale)
    model = Detector(siglip, dino)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    processor = SiglipImageProcessor.from_pretrained(weights / "siglip2_config", local_files_only=True)
    transform = Compose([Resize((size, size), interpolation=InterpolationMode.BICUBIC), ToTensor(),
                         Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def prepare(image):
        return {"siglip_pixels": processor(images=image, return_tensors="pt")["pixel_values"][0],
                "dinov2_pixels": transform(image)}

    def forward(pixels):
        return model(**pixels)

    return model, forward, prepare, {"siglip": processor.to_dict(), "dinov2": str(transform)}
