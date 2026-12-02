"""OpenCLIP local checkpoint/configuration loading helpers."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def local_dir(model_id: str) -> Path:
    return Path(__file__).resolve().parents[2] / "models" / model_id.replace("/", "__") / "weights"


def patch_openclip_config(source: Path, model_id: str, destination: Path) -> tuple[str, dict[str, Any]]:
    config = json.loads(source.read_text(encoding="utf-8"))
    model_cfg = config.get("model_cfg", {})
    text_cfg = model_cfg.get("text_cfg", {})
    directory = str(local_dir(model_id))
    # Tokenizer assets are part of the downloaded model directory.  The text
    # encoder config is a different repository for BiomedCLIP, so pointing it
    # at the CLIP config makes Transformers interpret it as a ViT (KeyError
    # 'vit').  Reconstruct the standard BERT-base structure locally; all of its
    # trained parameters are then loaded from the BiomedCLIP checkpoint.
    if "hf_tokenizer_name" in text_cfg:
        text_cfg["hf_tokenizer_name"] = directory
    if model_id == "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224":
        bert_config_dir = destination / "biomedbert_config"
        bert_config_dir.mkdir()
        bert_config = {
            "architectures": ["BertModel"], "model_type": "bert",
            "attention_probs_dropout_prob": 0.1, "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1, "hidden_size": 768,
            "initializer_range": 0.02, "intermediate_size": 3072,
            "layer_norm_eps": 1e-12, "max_position_embeddings": 512,
            "num_attention_heads": 12, "num_hidden_layers": 12,
            "pad_token_id": 0, "position_embedding_type": "absolute",
            "type_vocab_size": 2, "use_cache": True, "vocab_size": 30522,
        }
        (bert_config_dir / "config.json").write_text(json.dumps(bert_config), encoding="utf-8")
        text_cfg["hf_model_name"] = str(bert_config_dir)
    safe_name = model_id.replace("/", "--").replace(".", "_")
    path = destination / f"{safe_name}.json"
    # OpenCLIP's local registry expects the inner model_cfg rather than the
    # Hugging Face open_clip_config.json wrapper.
    path.write_text(json.dumps(model_cfg), encoding="utf-8")
    return safe_name, dict(config.get("preprocess_cfg", {}))



def choose_openclip_checkpoint(directory: Path) -> Path:
    preferred = [
        "open_clip_model.safetensors", "open_clip_pytorch_model.safetensors",
        "open_clip_pytorch_model.bin", "pytorch_model.bin", "model.safetensors",
    ]
    for name in preferred:
        path = directory / name
        if path.is_file():
            return path
    candidates = sorted(list(directory.glob("*.safetensors")) + list(directory.glob("*.pt")) + list(directory.glob("*.pth")) + list(directory.glob("*.bin")))
    if not candidates:
        raise RuntimeError("未找到可加载的 OpenCLIP 权重")
    return candidates[0]

