"""Hugging Face model construction and preprocessing."""

import json

from . import builders
from .model_output import labels as _labels


def build_huggingface(self):
    (torch, directory, backend) = (self.torch, self.model_dir, self.backend)
    known = {
        "hf_folder",
        "hf_parquet",
        "mambavision",
        "ahcd",
        "remaining_hf",
        "remaining_imatag",
        "remaining_itsnotai",
    }
    if backend not in known:
        raise ValueError(f"Unsupported model backend: {backend}")
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    if backend == "mambavision" and self.device.type == "musa":
        source = directory / "modeling_mambavision.py"
        text = source.read_text()
        old = "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn"
        if text.count(old) != 1:
            raise ValueError("Unexpected MambaVision selective-scan import")
        source.write_text(text.replace(old, "from classification_runtime.musa_ops import selective_scan_fn"))

    self.model = AutoModelForImageClassification.from_pretrained(
        directory, local_files_only=True, trust_remote_code=True
    )
    self.labels = _labels(self.model)
    if backend == "ahcd":
        builders.build_ahcd(self)
        return
    if backend == "mambavision":
        builders.build_mambavision(self)
        return
    if self.runtime.model_key.startswith("kawaimasa__"):
        from torchvision.transforms import Compose, Normalize, ToTensor

        self.transform = Compose(
            [ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        self.letterbox = True
    elif (
        backend == "hf_folder"
        and getattr(self.model.config, "model_type", "") == "timm_wrapper"
    ):
        from torchvision.transforms import Compose, Normalize, Resize, ToTensor

        config = self.model.config.pretrained_cfg
        size = int(config["input_size"][-1])
        self.transform = Compose(
            [Resize((size, size)), ToTensor(), Normalize(config["mean"], config["std"])]
        )
    else:
        self.processor = AutoImageProcessor.from_pretrained(
            directory, local_files_only=True, trust_remote_code=True
        )
    if backend == "remaining_itsnotai":
        meta = json.loads((directory / "source_meta.json").read_text())
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(0.1), torch.nn.Linear(int(meta["hidden_size"]), 2)
        )
        self.head.load_state_dict(
            torch.load(
                directory / "binary_head.pt", map_location="cpu", weights_only=True
            )
        )
        self.head.to(self.device).eval()
        self.labels = {0: "REAL", 1: "FAKE"}
