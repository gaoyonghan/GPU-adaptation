"""Use the upstream Transformers model and its saved image processor."""

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "codewithdark/vit-chest-xray"
# The checkpoint uses generic LABEL_i names; the model card defines their order.
LABELS = ["Cardiomegaly", "Edema", "Consolidation", "Pneumonia", "No Finding"]
SCHEMA = "multilabel-v1"
UNCERTAIN_TO_ZERO = False


class ChestViT(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixel_values=pixels).logits


class ProcessorTransform:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


def load_model(weights):
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        weights, local_files_only=True
    )
    if model.config.num_labels != len(LABELS):
        raise ValueError("The checkpoint must have five output labels")
    return ChestViT(model), ProcessorTransform(processor), processor.to_dict()
