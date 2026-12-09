"""Model-owned image/text feature adapters for the frozen checkpoint."""
from __future__ import annotations
import json
import sys
import time
import tempfile
from pathlib import Path
from typing import Any
MODEL_DIR = Path(__file__).resolve().parents[1]
ROOT = MODEL_DIR
def model_dir(model_id: str) -> Path:
    return MODEL_DIR / "weights"

def tensor_from_feature(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    for key in ("pooler_output", "text_embeds", "image_embeds", "last_hidden_state"):
        candidate = getattr(value, key, None)
        if isinstance(candidate, torch.Tensor):
            return candidate[:, 0] if key == "last_hidden_state" else candidate
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise TypeError(f"无法提取特征张量: {type(value).__name__}")

class TransformersAdapter:
    name = "Transformers AutoModel/AutoProcessor"

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        directory = model_dir(model_id)
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        tokenizer = getattr(self.processor, "tokenizer", None)
        model_max_length = getattr(tokenizer, "model_max_length", None)
        # Variable-length encoders (notably AltCLIP/XLM-R) should not be padded
        # to their 512-token ceiling for short class prompts.
        self.text_padding = True
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float16, low_cpu_mem_usage=True,
        ).eval().cuda()
        self.model_type = getattr(self.model.config, "model_type", "")
        if "siglip" in self.model_type:
            self.text_padding = "max_length"
            self.text_max_length = int(getattr(self.model.config.text_config, "max_position_embeddings", 64))
        else:
            self.text_max_length = None
        self.forward_seconds = 0.0
        self.forward_samples = 0

    def text_features(self, prompts: list[str]):
        import torch

        text_kwargs = {"return_tensors": "pt", "padding": self.text_padding, "truncation": True}
        if self.text_max_length is not None:
            text_kwargs["max_length"] = self.text_max_length
        inputs = dict(self.processor(text=prompts, **text_kwargs))
        inputs = {key: value.cuda(non_blocking=True) for key, value in inputs.items() if hasattr(value, "cuda")}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            if self.model_type == "chinese_clip":
                # Transformers 4.50+ constructs ChineseCLIPTextModel without a
                # pooler while get_text_features still reads pooler_output.
                # The model documentation defines the embedding as projected
                # final [CLS], so compute that path explicitly.
                output = self.model.text_model(**inputs)
                features = self.model.text_projection(output.last_hidden_state[:, 0])
            else:
                features = tensor_from_feature(self.model.get_text_features(**inputs))
        return torch.nn.functional.normalize(features.float(), dim=-1)

    def image_features(self, images: list[Any]):
        import torch

        inputs = dict(self.processor(images=images, return_tensors="pt"))
        inputs = {key: value.cuda(non_blocking=True) for key, value in inputs.items() if hasattr(value, "cuda")}
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            features = tensor_from_feature(self.model.get_image_features(**inputs))
        torch.cuda.synchronize()
        self.forward_seconds += time.perf_counter() - started
        self.forward_samples += len(images)
        return torch.nn.functional.normalize(features.float(), dim=-1)

class OpenCLIPAdapter:
    name = "OpenCLIP local config/checkpoint"

    def __init__(self, model_id: str):
        import open_clip
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from .openclip_weights import choose_openclip_checkpoint, patch_openclip_config

        directory = model_dir(model_id)
        config_path = directory / "open_clip_config.json"
        if not config_path.is_file():
            raise RuntimeError("缺少 open_clip_config.json")
        self.temporary = tempfile.TemporaryDirectory(prefix=".openclip-", dir=Path(__file__).resolve().parents[1] / "result")
        model_name, preprocess_cfg = patch_openclip_config(config_path, model_id, Path(self.temporary.name))
        open_clip.add_model_config(Path(self.temporary.name))
        checkpoint = choose_openclip_checkpoint(directory)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=str(checkpoint), precision="fp16", device="cuda", pretrained_hf=False,
            image_mean=tuple(preprocess_cfg["mean"]) if preprocess_cfg.get("mean") else None,
            image_std=tuple(preprocess_cfg["std"]) if preprocess_cfg.get("std") else None,
            image_interpolation=preprocess_cfg.get("interpolation"),
            image_resize_mode=preprocess_cfg.get("resize_mode"),
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.forward_seconds = 0.0
        self.forward_samples = 0

    def text_features(self, prompts: list[str]):
        import torch

        tokens = self.tokenizer(prompts).cuda(non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            features = self.model.encode_text(tokens)
        return torch.nn.functional.normalize(features.float(), dim=-1)

    def image_features(self, images: list[Any]):
        import torch

        pixels = torch.stack([self.preprocess(image) for image in images]).cuda(non_blocking=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            features = self.model.encode_image(pixels)
        torch.cuda.synchronize()
        self.forward_seconds += time.perf_counter() - started
        self.forward_samples += len(images)
        return torch.nn.functional.normalize(features.float(), dim=-1)

def load_adapter(model_id: str, backend: str):
    if backend == "Transformers AutoModel/AutoProcessor":
        return TransformersAdapter(model_id)
    if backend == "OpenCLIP":
        return OpenCLIPAdapter(model_id)
    raise RuntimeError(f"未适配此后端: {backend}")
