"""Frozen ImageNet class prompts and preprocessing used by this model."""
from __future__ import annotations
import re
import runpy
import string
import time
from pathlib import Path
from typing import Any
from shared.dataset_paths import raw_dataset
from . import reference_spec as claim_spec
DATA_DIR = raw_dataset("imagenet1k_validation/data")
CLASS_NAMES_FILE = Path(__file__).with_name("class_names.py")
PROMPTS_FILE = Path(__file__).with_name("prompt_templates.py")

def canonicalize(text: str, keep: str | None = None) -> str:
    text = text.replace("_", " ")
    if keep:
        text = keep.join(part.translate(str.maketrans("", "", string.punctuation)) for part in text.split(keep))
    else:
        text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text.lower()).strip()

def protocol_text(protocol: str) -> tuple[list[str], list[str]]:
    class_values = runpy.run_path(str(CLASS_NAMES_FILE))["CLIP_IMAGENET_CLASS_NAMES"]
    prompt_values = runpy.run_path(str(PROMPTS_FILE))["CLIP_PAPER_PROMPT_TEMPLATES"]
    if len(class_values) != 1000 or len(prompt_values) != 81 or prompt_values[-1] != "{}":
        raise RuntimeError("official reference-code constants changed unexpectedly")
    if protocol == "clip_80":
        return list(class_values), list(prompt_values[:-1])
    if protocol in {"bigvision_81", "bigvision_naflex_256"}:
        return (
            [canonicalize(value, keep=",") for value in class_values],
            [canonicalize(value, keep="{}") for value in prompt_values],
        )
    raise RuntimeError(f"unsupported official zero-shot protocol: {protocol}")

def build_classifier(adapter: Any, labels: list[str], templates: list[str], text_batch_size: int):
    import torch

    # Prompt order is class-major, matching the official evaluators.
    prompts = [template.format(label) for label in labels for template in templates]
    chunks = []
    for start in range(0, len(prompts), text_batch_size):
        chunks.append(adapter.text_features(prompts[start:start + text_batch_size]).cpu())
    features = torch.cat(chunks).reshape(len(labels), len(templates), -1).mean(dim=1)
    return torch.nn.functional.normalize(features, dim=-1).cuda(), prompts

def bigvision_image_features(adapter: Any, images: list[Any], resolution: int):
    """Equivalent implementation of Big Vision's square875 TF preprocessing."""
    import numpy as np
    import torch
    import torch.nn.functional as functional

    if adapter.__class__.__name__ != "TransformersAdapter":
        raise RuntimeError("bigvision_81 requires the pinned Transformers checkpoint adapter")
    tensors = []
    resized_size = int(resolution / 0.875)
    for image in images:
        array = np.asarray(image, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().unsqueeze(0)
        tensor = functional.interpolate(
            tensor, size=(resized_size, resized_size), mode="bilinear",
            align_corners=False, antialias=False,
        )
        # Big Vision's resize op clips and casts back to the input uint8 dtype.
        tensor = tensor.clamp(0, 255).to(torch.uint8).float()
        offset = (resized_size - resolution) // 2
        tensor = tensor[:, :, offset:offset + resolution, offset:offset + resolution]
        tensors.append(tensor.squeeze(0) / 127.5 - 1.0)
    pixels = torch.stack(tensors).cuda(non_blocking=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        features = adapter.model.get_image_features(pixel_values=pixels)
        from .adapters import tensor_from_feature
        features = tensor_from_feature(features)
    torch.cuda.synchronize()
    adapter.forward_seconds += time.perf_counter() - started
    adapter.forward_samples += len(images)
    return torch.nn.functional.normalize(features.float(), dim=-1)
