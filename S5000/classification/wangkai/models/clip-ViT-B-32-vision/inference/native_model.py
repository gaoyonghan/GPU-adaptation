"""Exact Qdrant ONNX initializers mapped into CLIPVisionModelWithProjection."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection, CLIPImageProcessor
from safetensors.torch import load_file

REVISION = 'e0c24ed0fa57fa3e4f97f30de74c51d944036ace'

class Processor:
    def __init__(self, weights):
        self.processor = CLIPImageProcessor.from_pretrained(str(weights), local_files_only=True)
    def __call__(self, **kwargs):
        return self.processor(**kwargs)

class NativeClassifier(torch.nn.Module):
    def __init__(self, weights, dtype=torch.float32):
        super().__init__()
        weights = Path(weights)
        cfg = CLIPVisionConfig.from_pretrained(str(weights), local_files_only=True)
        cfg._attn_implementation = 'eager'
        self.vision = CLIPVisionModelWithProjection(cfg)
        self.vision.load_state_dict(load_file(str(weights/'vision_from_onnx.safetensors')), strict=True)
        self.vision.to(dtype=dtype)
        self.register_buffer('text_features', load_file(str(weights/'imagenet_text_features.safetensors'))['text_features'].to(dtype))
        protocol = json.loads((weights/'zeroshot_protocol.json').read_text())
        self.synsets = protocol['synsets']
        self.config = SimpleNamespace(num_labels=1000, id2label={i:n for i,n in enumerate(protocol['class_names'])})
        self.data_config = protocol
    def forward(self, pixel_values):
        embeds = self.vision(pixel_values=pixel_values).image_embeds
        embeds = F.normalize(embeds, dim=-1)
        return SimpleNamespace(logits=100.0 * embeds @ self.text_features.T)
