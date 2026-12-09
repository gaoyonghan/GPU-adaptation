"""Model-specific predictor and synchronized NPU timing."""
from pathlib import Path
import json
from types import SimpleNamespace
from typing import Any

from PIL import Image


def load_hf_predictor(spec: dict[str, Any], weight_dir: Path, device: str, dtype: str):
    import torch
    from npu_runtime import ForwardTiming

    timing = ForwardTiming()
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection

    try:
        processor = AutoImageProcessor.from_pretrained(weight_dir, local_files_only=True, use_fast=False)
    except TypeError:
        processor = AutoImageProcessor.from_pretrained(weight_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(weight_dir, local_files_only=True)
    if hasattr(config, "use_pretrained_backbone"):
        config.use_pretrained_backbone = False
    model = AutoModelForObjectDetection.from_pretrained(weight_dir, config=config, local_files_only=True)
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model.to(device=torch.device(device), dtype=torch_dtype)
    model.eval()
    names = {int(key): str(value) for key, value in model.config.id2label.items()}

    def predict(image: Image.Image) -> list[tuple[list[float], float, int]]:
        width, height = image.size
        inputs = processor(images=image, return_tensors="pt")
        inputs = {
            key: value.to(device=device, dtype=torch_dtype if value.is_floating_point() else value.dtype)
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = timing.call(model, **inputs)
        cpu_outputs = SimpleNamespace(logits=outputs.logits.cpu(), pred_boxes=outputs.pred_boxes.cpu())
        target_sizes = torch.tensor([[height, width]])
        result = processor.post_process_object_detection(cpu_outputs, threshold=0.0, target_sizes=target_sizes)[0]
        ranked = sorted(
            zip(result["boxes"].detach().cpu().tolist(), result["scores"].detach().cpu().tolist(), result["labels"].detach().cpu().tolist()),
            key=lambda item: item[1], reverse=True,
        )
        return [(box, float(score), int(label)) for box, score, label in ranked[:300]]

    predict.timing = timing
    return names, predict
