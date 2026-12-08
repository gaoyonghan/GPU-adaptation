"""DenseNet-121 architecture and preprocessing from the upstream model card."""

import torch
from safetensors.torch import load_file
from torchvision import models, transforms

MODEL_ID = "itsomk/chexpert-densenet121"
LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]
SCHEMA = "chexpert-auroc-v1"
UNCERTAIN_TO_ZERO = True


class DenseNet121CheXpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.densenet = models.densenet121(weights=None)
        features = self.densenet.classifier.in_features
        self.densenet.classifier = torch.nn.Linear(features, len(LABELS))

    def forward(self, pixels):
        return self.densenet(pixels)


def load_model(weights):
    model = DenseNet121CheXpert()
    model.load_state_dict(load_file(weights / "pytorch_model.safetensors"), strict=True)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    preprocessing = {
        "resize": [224, 224],
        "interpolation": "bilinear",
        "antialias": True,
        "mean": mean,
        "std": std,
        "rescale": "1/255",
        "color": "RGB",
    }
    return model, transform, preprocessing
