"""Load the unchanged three-head FairFace CLIP architecture."""

import json

import torch
from safetensors.torch import load_file
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel


class MultiTaskClipVisionModel(torch.nn.Module):
    def __init__(self, config, sizes):
        super().__init__()
        self.vision_model = CLIPVisionModel(config)
        self.tasks = tuple(sizes)
        for name, count in sizes.items():
            setattr(self, name + "_head", torch.nn.Linear(config.hidden_size, count))

    def forward(self, pixel_values):
        features = self.vision_model(pixel_values=pixel_values).pooler_output
        return {name: getattr(self, name + "_head")(features) for name in self.tasks}


def build_model(weights, sizes):
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    model = MultiTaskClipVisionModel(CLIPVisionConfig(**config["vision_config"]), sizes)
    model.load_state_dict(load_file(weights / "model.safetensors"), strict=True)
    processor = CLIPImageProcessor.from_pretrained(weights, local_files_only=True)

    def transform(image):
        return processor(images=image, return_tensors="pt")["pixel_values"][0]

    return model, model, transform, processor.to_dict()
